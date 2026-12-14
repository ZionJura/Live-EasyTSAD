"""Run the method through the existing `scripts/tsad exp` + LiveLeaderBoard pipeline.

Nothing here evaluates anything itself: the harness only writes experiment specs
into `<task>/runs/`, invokes `scripts/tsad exp` (synchronously for SMOKE,
detached for EVALUATE) and reads back the run directories the pipeline writes
to method-local reproduction/runs metadata and native ROOT/Results scientific files.

Failures are typed by `classify_failure` so the agent knows which files a
repair may touch (`ALLOWED_SCOPE`).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import signal
import shutil
import subprocess
import tomllib
import uuid
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import tomlkit

from LiveLeaderBoard.pipeline.dataset_variants import PSM_VARIANT, prepare_psm, variant_metadata

from .config import GPUSelectionError, HarnessError, ROOT, load, isolated_subprocess_env
from .guard import load_registry
from .task import Task, now

TSAD = ROOT / "scripts" / "tsad"
RESULTS = ROOT / "LiveLeaderBoard" / "results"
RUNS = RESULTS / "runs"
LOGS = RESULTS / "logs"
RUN_ID_RE = re.compile(r"run_id=(\d{8}T\d{6}Z)")

FAILURE_CLASSES = ("ALGORITHM_IMPLEMENTATION", "ENVIRONMENT", "ADAPTER_INTERFACE",
                   "RESOURCE_EXECUTION", "UNKNOWN")
ALLOWED_SCOPE = {
    "ENVIRONMENT": "the method's own env only (envs/<env>/pyproject.toml via `scripts/tsad add`; "
                   "registry entry); never a shared env",
    "ADAPTER_INTERFACE": "EasyTSAD/Methods/<M>/<M>.py (+ __init__.py, config.toml layout): shapes, "
                         "lifecycle, score alignment",
    "ALGORITHM_IMPLEMENTATION": "EasyTSAD/Methods/<M>/, preserving the official source and "
                                "algorithm settings",
    "RESOURCE_EXECUTION": "runtime settings only (device, inference batch size, num_workers); "
                          "never the algorithm",
    "UNKNOWN": "diagnose first (read the log); ask the human if the cause is outside the method",
}


# ------------------------------------------------------------------ registry
def _registry() -> dict:
    """`[envs]` of envs/registry.toml; {} when it does not parse (see guard.load_registry)."""
    return load_registry()[0]


def method_env(method: str) -> str | None:
    """Name of the uv env `method` is registered to in envs/registry.toml (first match)."""
    return next((e for e, s in _registry().items() if method in s.get("methods", [])), None)


# --------------------------------------------------------------------- specs
def spec_name(task: Task, kind: str) -> str:
    return f"harness_{task.method}_{kind}"


def _method_defaults(method: str) -> dict:
    p = load().methods_dir / method / "config.toml"
    try:
        with open(p, "rb") as f:
            return tomllib.load(f).get("Model_Params", {}).get("Default", {})
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def epochs_claim(task: Task) -> dict | None:
    """Contract claim `train.epochs`, if any."""
    try:
        claims = json.loads((task.dir / "contract.json").read_text()).get("claims", [])
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    return next((c for c in claims if isinstance(c, dict) and c.get("id") == "train.epochs"), None)


def non_iterative(claim: dict | None) -> bool:
    """A `train.epochs` claim that declares no epoch loop (value null / 0 / "n/a", or iterative=false)."""
    v = claim.get("value") if isinstance(claim, dict) else 1
    return isinstance(claim, dict) and (claim.get("iterative") is False or v is None
                                        or (v == 0 and not isinstance(v, bool))
                                        or str(v).strip().lower() == "n/a")


def epochs_key(task: Task) -> str | None:
    """config.toml key holding the epoch count (contract claim `train.epochs`.config_key)."""
    key = (epochs_claim(task) or {}).get("config_key")
    if not isinstance(key, str) or not key:
        return None
    key = key.split(".")[-1] if key.startswith("Model_Params.") else key
    return key if key in _method_defaults(task.method) else None


def evaluation_identity(task: Task, plan: dict, dataset: str) -> str:
    path = task.method_dir / "config.toml"
    config = tomllib.loads(path.read_text()) if path.exists() else {}
    parameters = config.get("Model_Params", {})
    try:
        variant = variant_metadata(plan.get("dataset_dir", ROOT / "datasets"), plan.get("dataset_type", "UTS"), dataset)
    except FileNotFoundError:
        # Coverage can plan this variant before the first production launch.
        variant = None
    base_dataset = variant["base_dataset"] if variant else None
    identity = {"method": task.method, "dataset": dataset,
        "data": config.get("Data_Params", {}),
        "parameters": {**parameters.get("Default", {}), **parameters.get(base_dataset, {}),
                       **parameters.get(dataset, {})},
        "evaluation": {key: value for key, value in plan.items()
            if key not in ("name", "methods", "datasets", "gpus", "compute_device", "recover_publication",
                           "min_gpu_memory_mib", "preferred_gpus",
                           "async_score_io", "monitor_gpu", "curve_workers", "require_cuda_execution")}}
    if variant:
        identity["dataset_variant"] = variant
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:16]


def completed_evaluations(task: Task, plans: list[dict]) -> dict:
    """Find full published results for the requested benchmark settings."""
    native = task.method_dir / "reproduction/runs"
    by_protocol = {(p["schema"], d): p for p in plans for d in p["datasets"]}
    candidates = list(native.glob("*/*/*/manifest.json"))
    candidates += list((RUNS / task.method).glob("*/*/*/manifest.json"))
    config_path = task.method_dir / "config.toml"
    method_config = tomllib.loads(config_path.read_text()) if config_path.is_file() else {}
    parameters = method_config.get("Model_Params", {})
    global_path = ROOT / "EasyTSAD/Controller/GlobalCfg.toml"
    defaults = tomllib.loads(global_path.read_text()) if global_path.is_file() else {}
    completed = {}
    for path in candidates:
        try:
            manifest = json.loads(path.read_text())
            key = (manifest.get("schema"), manifest.get("dataset"))
            plan = by_protocol.get(key)
            if not plan or manifest.get("method") != task.method or manifest.get("status") != "success":
                continue
            config = manifest.get("config") or {}
            variant = variant_metadata(plan.get("dataset_dir", ROOT / "datasets"), plan.get("dataset_type", "UTS"), key[1])
            if config.get("dataset_variant") != variant:
                continue
            base_dataset = variant["base_dataset"] if variant else None
            if (manifest.get("dataset_type") != plan.get("dataset_type", "UTS")
                    or manifest.get("partial") or config.get("curves") or plan.get("curves")
                    or config.get("seed") != plan.get("seed", 2026)
                    or set(config.get("evals") or []) != set(plan["evals"])):
                continue
            if any(plan.get(name) != config.get(name) for name in ("src_datasets", "dst_datasets")):
                continue
            settings = plan.get("global_cfg") or {}
            dataset_settings = {**defaults.get("DatasetSetting", {}), **settings.get("DatasetSetting", {})}
            if any(config.get(name) != dataset_settings[name] for name in ("train_proportion", "valid_proportion")
                   if name in dataset_settings):
                continue
            eval_settings = {**defaults.get("EvalSetting", {}), **settings.get("EvalSetting", {})}
            if eval_settings:
                margins = {**defaults.get("EvalSetting", {}).get("margin", {}),
                           **settings.get("EvalSetting", {}).get("margin", {})}
                margin = margins.get(key[1], margins.get(base_dataset, margins.get("default", [0, 0]))) if eval_settings.get("use_margin") else [0, 0]
                if config.get("margins") != list(margin):
                    continue
            transfer = deepcopy(defaults.get("Transfer", {}))
            for name, values in settings.get("Transfer", {}).items():
                transfer[name] = {**transfer.get(name, {}), **values}
            if key[0] in ("zero_shot", "zero_shot_cross_ds") and transfer and config.get("transfer") != transfer:
                continue
            # Historical hashes include a different source snapshot. Compare
            # the recorded scientific overrides before allowing reuse.
            override = (plan.get("overrides") or {}).get(task.method, {})
            by_dataset = override.get("hparams_by_dataset", {})
            expected = {**parameters.get("Default", {}), **parameters.get(base_dataset, {}),
                        **parameters.get(key[1], {}), **override.get("hparams", {}),
                        **by_dataset.get(base_dataset, {}), **by_dataset.get(key[1], {})}
            if config.get("hparams", {}) != expected:
                continue
            data_params = {"preprocess": "raw", "diff_order": 0,
                           **method_config.get("Data_Params", {}), **override.get("data", {})}
            if config.get("data_params") != data_params:
                continue
            if manifest.get("result_format") == "easytsad-v1":
                if not manifest.get("canonical_metrics_committed"):
                    continue
                hashes = manifest.get("result_sha256") or {}
                valid_results = True
                for name in ("all_path", "avg_path"):
                    reference = manifest[name]
                    result_path = (ROOT / reference).resolve()
                    if (not result_path.is_relative_to(ROOT.resolve())
                            or hashlib.sha256(result_path.read_bytes()).hexdigest() != hashes.get(name, hashes.get(reference))):
                        valid_results = False
                        break
                if not valid_results:
                    continue
            elif not json.loads(path.with_name("metrics.json").read_text()).get("summary"):
                continue
            finished = manifest.get("finished_at") or ""
            if key in completed and completed[key]["finished_at"] >= finished:
                continue
            completed[key] = {"status": "success", "manifest": str(path.relative_to(ROOT)),
                "run_dir": str(path.parent.relative_to(ROOT)), "run_id": manifest.get("run_id"),
                "schema": key[0], "dataset": key[1], "dataset_type": manifest["dataset_type"],
                "config_hash": manifest.get("config_hash"), "finished_at": finished,
                "configIdentity": evaluation_identity(task, plan, key[1])}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return completed


def evaluation_config(task: Task) -> dict:
    """Return independent evaluation config, merging global, task spec, then state."""
    effective = deepcopy(load()["eval"])
    effective.update(deepcopy(getattr(task, "spec", {}).get("evaluation") or {}))
    effective.update(deepcopy(getattr(task, "state", {}).get("evaluation") or {}))
    return effective


def write_spec(task: Task, kind: str, *, epochs: int | None = None,
               hparams: dict | None = None, evaluation: dict | None = None, **fields) -> Path:
    """Write `<task>/runs/<kind>.toml` for `scripts/tsad exp`.

    kind "smoke" uses `[smoke]` (one dataset, a curve subset), "eval" uses
    evaluation_config(task) with optional `evaluation` overrides.
    `epochs` is mapped through the contract's `train.epochs` config_key (skipped
    when unknown); `hparams` are extra hparam overrides; other keyword arguments
    replace top-level spec fields (e.g. `datasets=[...]`).
    """
    cfg = load()
    if kind == "smoke":
        s = cfg["smoke"]
        spec = {"name": spec_name(task, kind), "schema": s["schema"], "dataset_type": s["dataset_type"],
                "datasets": [s["dataset"]], "curves": list(s["curves"])}
    elif kind == "eval":
        s = evaluation_config(task)
        s.update(evaluation or {})
        spec = {"name": spec_name(task, kind), "schema": s["schema"], "dataset_type": s["dataset_type"],
                "datasets": list(s["datasets"])}
    else:
        raise ValueError(f"unknown spec kind {kind!r}")
    spec.update(methods=[task.method], evals=list(s["evals"]),
                seed=int((s if kind == "eval" else cfg["eval"]).get("seed", 2026)),
                isolate_workdir=True)
    spec.update(fields)
    strict_cuda = cfg["eval"].get("require_cuda_execution") is True
    if kind == "smoke" and strict_cuda:
        spec.update(require_cuda=True, require_cuda_execution=True)
    if kind == "eval":
        if (strict_cuda or s.get("compute_device") == "cuda") and s.get("recover_publication") is not True:
            spec["require_cuda"] = True
        if strict_cuda and s.get("recover_publication") is not True:
            spec["require_cuda_execution"] = True
        for key in ("src_datasets", "dst_datasets", "dataset_dir", "curves", "global_cfg",
                    "overrides", "recover_publication", "mts_input_layout", "curve_workers",
                    "async_score_io", "monitor_gpu"):
            if key in s:
                spec[key] = deepcopy(s[key])
    hp = dict(hparams or {})
    if epochs is not None and (key := epochs_key(task)):
        hp[key] = int(epochs)
    doc = tomlkit.document()
    doc.add(tomlkit.comment(f"generated by tsad_harness.runner.write_spec ({kind}) at {now()}"))
    for k, v in spec.items():
        doc[k] = v
    if hp:
        doc["overrides"] = {task.method: {"hparams": hp}}
    out = task.dir / "runs" / f"{kind}.toml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tomlkit.dumps(doc))
    return out


# --------------------------------------------------------------- run reading
def find_run(method: str, schema: str, dataset: str, *, run_id: str | None = None,
             experiment: str | None = None, attempt_id: str | None = None,
             strict_io: bool = False) -> Path | None:
    """Find method-local metadata, retaining read compatibility with historical runs."""
    metadata = load().methods_dir / method / "reproduction" / "runs"
    candidates = list(metadata.glob(f"{attempt_id or '*'}/{schema}/{dataset}/manifest.json"))
    legacy = RUNS / method / schema / dataset
    candidates += list(legacy.glob(f"{run_id or '*'}/manifest.json"))
    best, best_at = None, ""
    for path in candidates:
        try:
            manifest = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            continue
        except OSError:
            if strict_io:
                raise
            continue
        if run_id and manifest.get("run_id", path.parent.name) != run_id:
            continue
        if attempt_id and manifest.get("attempt_id", path.parents[2].name if path.is_relative_to(metadata) else None) != attempt_id:
            continue
        if any(manifest.get(key, value) != value for key, value in
               (("method", method), ("schema", schema), ("dataset", dataset))):
            continue
        if experiment and manifest.get("experiment") != experiment:
            continue
        at = manifest.get("finished_at") or manifest.get("started_at") or ""
        if at >= best_at:
            best, best_at = path.parent, at
    return best


def check_scores(run_dir: Path | None, expected: int | None = None) -> dict:
    """Load scores/*.npy: each must be a non-empty, 1-D, all-finite array."""
    problems, lengths = [], {}
    score_dir = run_dir / "scores" if run_dir else None
    selected = None
    if run_dir and (run_dir / "manifest.json").exists():
        manifest = json.loads((run_dir / "manifest.json").read_text())
        if manifest.get("score_dir"):
            score_dir = ROOT / manifest["score_dir"]
            if isinstance(manifest.get("scored_curves"), list):
                selected = manifest["scored_curves"]
            elif isinstance(manifest.get("config", {}).get("curves"), list):
                selected = manifest["config"]["curves"]
    archive = None
    if run_dir and score_dir == run_dir / "scores" and (run_dir / "scores.npz").is_file():
        archive = run_dir / "scores.npz"
    archived = {}
    if archive:
        from zipfile import BadZipFile, ZipFile
        try:
            with ZipFile(archive) as bundle:
                archived = {Path(name).stem: name for name in bundle.namelist()
                            if name.endswith(".npy") and Path(name).name == name}
        except (OSError, BadZipFile) as error:
            problems.append(f"cannot open archived scores: {error}")
    if score_dir and selected is not None:
        files = []
        for curve in sorted(set(selected)):
            path = score_dir / (curve + ".npy")
            if path.exists():
                files.append(path)
            elif curve not in archived:
                problems.append(f"{curve}: score file missing")
    else:
        files = sorted(score_dir.glob("*.npy")) if score_dir else []
    loose = {path.stem: path for path in files}
    selected_names = sorted(set(loose) | (set(archived) if selected is None else set(archived).intersection(selected)))
    for curve in selected_names:
        try:
            if curve in loose:
                a = np.load(loose[curve], allow_pickle=False)
            else:
                with ZipFile(archive) as bundle, bundle.open(archived[curve]) as member:
                    a = np.load(member, allow_pickle=False)
        except Exception as e:  # corrupt or object array
            problems.append(f"{curve}: cannot load ({type(e).__name__}: {e})")
            continue
        lengths[curve] = int(a.size)
        if a.ndim != 1:
            problems.append(f"{curve}: score array has shape {a.shape}, expected 1-D")
        elif a.size == 0:
            problems.append(f"{curve}: empty score array")
        elif not np.issubdtype(a.dtype, np.number):
            problems.append(f"{curve}: non-numeric dtype {a.dtype}")
        elif not np.isfinite(a).all():
            problems.append(f"{curve}: {int((~np.isfinite(a)).sum())} non-finite values (NaN/inf)")
    if not selected_names:
        problems.append("no score files written")
    elif expected is not None and len(selected_names) != expected:
        problems.append(f"{len(selected_names)} score files, expected {expected}")
    return {"ok": not problems, "n_files": len(selected_names), "lengths": lengths, "problems": problems}


def _latest_progress_summary(path: Path, run_id: str | None) -> dict | None:
    """Start at the tail and stop at the first summary for this run."""
    def newest_lines(stream):
        position = stream.seek(0, os.SEEK_END)
        remainder = b""
        at_end = True
        while position:
            count = min(position, 65536)
            position -= count
            stream.seek(position)
            remainder, *lines = (stream.read(count) + remainder).split(b"\n")
            for line in reversed(lines):
                if at_end:
                    # The last fragment may be an append in progress.
                    at_end = False
                else:
                    yield line
        if not at_end:
            yield remainder

    try:
        with path.open("rb") as stream:
            for line in newest_lines(stream):
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                if run_id and event.get("run_id") not in (None, run_id):
                    continue
                if event.get("type") == "dataset_started":
                    break
                if event.get("type") in ("curve_evaluated", "dataset_finished"):
                    data = event.get("data")
                    if isinstance(data, dict) and isinstance(data.get("summary"), dict):
                        return data["summary"]
    except OSError:
        pass
    return None


def read_summary(run_dir: Path | None, *, manifest: dict | None = None) -> dict:
    """Read this attempt's trusted progress; canonical averages are the fallback.

    A partial attempt can point at a previous complete native pair, so its live
    event summary takes precedence. No metric copy is written by the harness.
    """
    if run_dir is None:
        return {}
    if manifest is None:
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text())
        except (OSError, ValueError):
            manifest = {}
    summary = _latest_progress_summary(run_dir / "progress.jsonl", manifest.get("run_id"))
    if summary is not None:
        return summary
    if manifest.get("result_format") == "easytsad-v1":
        if not manifest.get("canonical_metrics_committed") or not manifest.get("avg_path"):
            return {}
        path = ROOT / manifest["avg_path"]
        try:
            payload = path.read_bytes()
            expected = manifest.get("result_sha256", {})
            checksum = expected.get(manifest["avg_path"], expected.get("avg_path"))
            if checksum and hashlib.sha256(payload).hexdigest() != checksum:
                return {}
            native = json.loads(payload)
        except (OSError, ValueError):
            return {}
        return {key: native[name] if isinstance(native[name], dict) else {"value": native[name]}
                for key, name in manifest.get("metric_keys", {}).items() if name in native}
    try:
        return json.loads((run_dir / "metrics.json").read_text()).get("summary", {})
    except (OSError, ValueError):
        return {}


def _tail(p: Path | None, n: int = 4000, *, strict_io: bool = False) -> str:
    if p is None:
        return ""
    try:
        return p.read_text(errors="replace")[-n:]
    except FileNotFoundError:
        import gzip
        try:
            with gzip.open(str(p) + ".gz", mode="rt", errors="replace") as stream:
                tail = ""
                for block in iter(lambda: stream.read(65536), ""):
                    tail = (tail + block)[-n:]
                return tail
        except FileNotFoundError:
            return ""
        except (OSError, EOFError):
            if strict_io:
                raise
            return ""
    except OSError:
        if strict_io:
            raise
        return ""


def _killpg(proc: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=30)
            return
        except (ProcessLookupError, subprocess.TimeoutExpired):
            continue


def source_hash(method_dir: Path) -> str:
    """sha1 over the method's source inputs (*.py and config.toml, paths + contents)."""
    h = hashlib.sha1()
    files = []
    for directory, children, names in os.walk(method_dir):
        children[:] = [name for name in children if name not in
                       {"__pycache__", ".venv", "venv", ".git", "reproduction"}]
        files.extend(Path(directory) / name for name in names if name.endswith(".py") or name == "config.toml")
    for f in sorted(files):
        h.update(str(f.relative_to(method_dir)).encode() + b"\0")
        try:
            h.update(f.read_bytes())
        except OSError:
            pass
        h.update(b"\0")
    return h.hexdigest()


def snapshot_results(method: str, schema: str, datasets: list[str], attempt: str | None) -> dict:
    """Preserve only the datasets about to be written, while the method lease is held."""
    for name in [method, schema, *datasets]:
        if not name or name in ('.', '..') or '/' in name or '\\' in name:
            raise HarnessError("Invalid result snapshot path component")
    sources = [(kind, dataset, ROOT / 'Results' / kind / method / schema / dataset)
               for kind in ('Scores', 'Evals') for dataset in datasets]
    sources = [(kind, dataset, path) for kind, dataset, path in sources if path.is_dir()]
    if not sources:
        return {}
    parent = ROOT / 'runtime' / 'snapshots' / method
    parent.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest = parent / (stamp + '-' + uuid.uuid4().hex[:8])
    partial = parent / ('.partial-' + uuid.uuid4().hex)
    try:
        for kind, dataset, source in sources:
            target = partial / kind / schema / dataset
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target, symlinks=True)
        digest = hashlib.sha256()
        for path in sorted(partial.rglob('*')):
            if path.is_symlink():
                raise HarnessError('Result snapshots cannot contain symlinks')
            if path.is_file():
                digest.update(path.relative_to(partial).as_posix().encode() + b'\0')
                with path.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(chunk)
                digest.update(b'\0')
        code = hashlib.sha256()
        method_dir = ROOT / 'EasyTSAD' / 'Methods' / method
        for directory, children, names in os.walk(method_dir):
            children[:] = sorted(n for n in children if n not in
                                 {'__pycache__', '.venv', 'venv', '.git', 'reproduction'})
            for name in sorted(names):
                if name.endswith('.py') or name == 'config.toml':
                    path = Path(directory) / name
                    code.update(path.relative_to(method_dir).as_posix().encode() + b'\0' + path.read_bytes() + b'\0')
        partial.rename(dest)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    for old in sorted(p for p in parent.iterdir() if p.is_dir() and not p.name.startswith('.'))[:-3]:
        shutil.rmtree(old)
    return {'previousResultSnapshot': dest.relative_to(ROOT).as_posix(),
            'code_sha256': code.hexdigest(), 'artifact_sha256': digest.hexdigest()}


def _gpu(section: str) -> str | None:
    cfg = load()
    g = str(cfg[section].get("gpus", cfg["eval"].get("gpus", "")) or "").strip()
    return g or None




def gpu_compute_active(gpu_token: str) -> bool | None:
    """Return True if the specified GPU UUID/index has active compute apps, False if confirmed idle, None if unverifiable."""
    token = str(gpu_token or "").strip()
    if not token or token == "cpu" or token.startswith("cpu:"):
        return False
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True, env=isolated_subprocess_env(),
        )
        uuids = set()
        for line in query.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                idx, uuid = parts[0], parts[1]
                if token == idx or (token.startswith("GPU-") and uuid.startswith(token)):
                    uuids.add(uuid)
        if not uuids:
            return None
        procs = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True, env=isolated_subprocess_env(),
        )
        for line in procs.stdout.splitlines():
            if line.strip() and line.split(",", 1)[0].strip() in uuids:
                return True
        return False
    except (OSError, subprocess.SubprocessError):
        return None


def discover_resources(gpus: str | None = None, *, min_gpu_memory_mib: int | float = 0,
                       preferred_gpus: str | None = None,
                       managed_gpu_processes: dict[str, int] | None = None) -> dict:
    """Inspect resources without torch; select idle GPUs or the scheduler's CPU slot.

    None, an empty string and "auto" respect CUDA_VISIBLE_DEVICES. Explicit
    indices/UUIDs override that mask; "cpu" and "-1" force CPU. An empty returned
    `gpus` string means omit --gpus (scripts/tsad.py uses one None slot).
    Busy or unmeasurable visible GPUs raise a retryable HarnessError. This is a
    snapshot, not a reservation; callers must rediscover immediately before launch.
    Automatic selection ranks idle GPUs first, then eligible managed GPUs, using
    preference and free memory within each group.
    Preferences are indices/UUIDs and never expand visibility or explicit selections.
    """
    if (isinstance(min_gpu_memory_mib, bool) or not isinstance(min_gpu_memory_mib, (int, float))
            or not 0 <= min_gpu_memory_mib < float("inf")):
        raise HarnessError("Evaluation min_gpu_memory_mib must be a finite non-negative number")
    if preferred_gpus is not None and not isinstance(preferred_gpus, str):
        raise HarnessError("Evaluation preferred_gpus must be a comma-separated string of GPU indices or UUIDs")
    preferred = [token.strip() for token in (preferred_gpus or "").split(",") if token.strip()]
    if any(not (token.isdigit() or (token.startswith("GPU-") and len(token) > 4)) for token in preferred):
        raise HarnessError("Evaluation preferred_gpus must contain GPU indices or UUIDs")
    requested = (gpus or "auto").strip() or "auto"
    automatic = requested.lower() == "auto"
    cfg = load()
    allowlist = set(getattr(cfg, "gpu_uuids", ()))
    reserve_gb = cfg.raw.get("scheduler", {}).get("gpu_reserve_gb", 0)
    try:
        reserve_mib = max(0, int(float(reserve_gb) * 1024))
    except (TypeError, ValueError):
        raise HarnessError("scheduler.gpu_reserve_gb must be a non-negative number") from None
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    selection = mask if automatic else requested
    resources = {"gpus": "", "cpu_count": os.cpu_count() or 1, "devices": [],
                 "requested_gpus": requested, "cuda_visible_devices": mask,
                 "source": "nvidia-smi", "discovered_at": now(),
                 "min_gpu_memory_mib": min_gpu_memory_mib, "preferred_gpus": preferred_gpus,
                 "gpu_reserve_mib": reserve_mib}
    if selection is not None and selection.strip().lower() in ("", "cpu", "-1"):
        resources["reason"] = "CPU explicitly selected or CUDA devices hidden"
        return resources
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True, env=isolated_subprocess_env(),
        )
    except (OSError, subprocess.SubprocessError) as error:
        resources["reason"] = f"GPU discovery unavailable: {type(error).__name__}: {error}"
        return resources

    def number(value: str) -> float | None:
        try:
            parsed = float(value)
            return parsed if 0 <= parsed < float("inf") else None
        except ValueError:
            return None

    from .phase3 import nvml_memory

    memory = nvml_memory()
    devices = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6 or not fields[0].isdigit() or not fields[1]:
            continue
        total, used, free, utilization = [number(value) for value in fields[2:]]
        total, used, free = memory.get(fields[1], (total, used, free))
        idle = (total is not None and total > 0 and free is not None and free > 0
                and used is not None and used <= 256 and utilization is not None and utilization <= 5)
        devices.append({"index": int(fields[0]), "uuid": fields[1],
                        "total_memory_mib": total, "used_memory_mib": used,
                        "free_memory_mib": free, "utilization_gpu_percent": utilization,
                        "idle": idle})
    if not devices:
        resources["reason"] = "No GPUs reported by nvidia-smi"
        return resources
    if allowlist:
        devices = [device for device in devices if device["uuid"] in allowlist]
        if not devices:
            raise GPUSelectionError("No discovered GPU matches the physical host.gpus allowlist")
    if selection is not None:
        visible = []
        for token in selection.split(","):
            token = token.strip()
            matches = [device for device in devices
                       if token == str(device["index"])
                       or (token.startswith("GPU-") and device["uuid"].startswith(token))]
            if len(matches) != 1 or matches[0] in visible:
                if automatic:
                    continue
                raise GPUSelectionError("GPU selection is invalid, duplicated or outside the allowlist")
            visible.append(matches[0])
        devices = visible
    resources["devices"] = devices
    resources["idle_policy"] = {"max_used_memory_mib": 256, "max_utilization_gpu_percent": 5}
    if not devices:
        resources["reason"] = "No GPUs visible through CUDA_VISIBLE_DEVICES"
        return resources
    try:
        processes = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True, env=isolated_subprocess_env(),
        )
        active = Counter()
        for line in processes.stdout.splitlines():
            if line.strip():
                active[line.split(",", 1)[0].strip()] += 1
        for device in devices:
            count = active[device["uuid"]]
            device["compute_active"] = bool(count)
            device["idle"] = device["idle"] and not device["compute_active"]
            # A lease count is not process ownership: an external process may
            # have replaced a managed one. Until identities are verified,
            # never share a GPU on the strength of that count alone.
            device["shareable"] = False
    except (OSError, subprocess.SubprocessError) as error:
        raise HarnessError("RESOURCE_EXECUTION (retryable): cannot verify GPU compute processes; "
                           f"retry discover_resources or launch_eval later: {error}") from error
    selected = [device for device in devices if device["idle"] or device["shareable"]]
    if not selected or (not automatic and len(selected) != len(devices)):
        raise HarnessError("RESOURCE_EXECUTION (retryable): requested/visible GPUs are busy or their "
                           "idle state cannot be verified; retry discover_resources or launch_eval later")
    required_memory = min_gpu_memory_mib + reserve_mib
    def _fits_memory(device: dict) -> bool:
        free = device["free_memory_mib"]
        if free >= required_memory:
            return True
        total = device["total_memory_mib"]
        # When an exclusive idle GPU can hold the method's peak memory itself,
        # do not permanently exclude it solely because peak + reserve_mib exceeds total VRAM.
        if (reserve_mib > 0 and device["idle"] and not device["compute_active"]
                and total is not None and min_gpu_memory_mib <= free
                and required_memory > total):
            capped = max(min_gpu_memory_mib, int(total) - 1024)
            return free >= min(required_memory, capped)
        return False
    eligible = [device for device in selected if _fits_memory(device)]
    if not eligible or (not automatic and len(eligible) != len(selected)):
        raise HarnessError(f"RESOURCE_EXECUTION (retryable): requested/visible idle GPUs do not meet "
                           f"min_gpu_memory_mib={required_memory}; retry on a GPU with more free memory")
    if automatic:
        def preference(device: dict) -> tuple:
            rank = next((index for index, token in enumerate(preferred)
                         if token == str(device["index"])
                         or (token.startswith("GPU-") and device["uuid"].startswith(token))), len(preferred))
            return not device["idle"], rank, -device["free_memory_mib"]

        eligible.sort(key=preference)
    resources["gpus"] = ",".join(device["uuid"] if allowlist else str(device["index"]) for device in eligible)
    return resources


# --------------------------------------------------------------------- smoke
def run_smoke(task: Task, *, epochs: int | None = None) -> dict:
    """Synchronous smoke run; returns status, run dir, metrics, typed failure and score check.

    The epoch count is capped by `[smoke].max_epochs` and by the method's own default.
    The result is also stored as `runs/smoke-<n>.json` and `runs/smoke_latest.json`.
    """
    cfg = load()
    s = cfg["smoke"]
    n = task.bump("smoke_runs")
    cap = int(s.get("max_epochs", 2))
    ep = min(int(epochs), cap) if epochs else cap
    key = epochs_key(task)
    if key and isinstance(_method_defaults(task.method).get(key), int):
        ep = min(ep, _method_defaults(task.method)[key])
    warning = None
    if not key and not non_iterative(epochs_claim(task)):
        warning = ("no epoch cap applied: contract claim train.epochs has no config_key present in "
                   "config.toml [Model_Params.Default], so the smoke run trains with the method's full "
                   "epoch count (add the config_key, or mark the claim \"iterative\": false)")
    spec = write_spec(task, "smoke", epochs=ep if key else None)
    src_hash = source_hash(task.method_dir)
    cmd = [str(TSAD), "exp", str(spec), "--methods", task.method, "--force"]
    strict_cuda = cfg["eval"].get("require_cuda_execution") is True
    env = isolated_subprocess_env(cfg.network_env())
    g = _gpu("smoke")
    if strict_cuda or getattr(cfg, "gpu_allowlist", None):
        g = evaluation_resources({}, g, strict_cuda=strict_cuda)["gpus"]
        env["CUDA_VISIBLE_DEVICES"] = g.split(",")[0]
    if strict_cuda:
        env["TSAD_REQUIRE_CUDA"] = "1"
    if g:
        cmd += ["--gpus", g.split(",")[0].strip()]
    out_path = task.dir / "runs" / f"smoke-{n:03d}.out"
    task.log("runner/smoke_start", n=n, cmd=cmd, epochs=ep if key else None, epochs_key=key,
             warning=warning)
    timeout = 60 * float(s.get("timeout_minutes", 30))
    status, rc = None, None
    with open(out_path, "w") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _killpg(proc)
            status = "timeout"
    exp_out = _tail(out_path, 100_000)
    m = RUN_ID_RE.search(exp_out)
    run_id = m.group(1) if m else None
    run_dir = find_run(task.method, s["schema"], s["dataset"], run_id=run_id,
                       experiment=spec_name(task, "smoke")) if run_id else None
    man = {}
    if run_dir:
        try:
            man = json.loads((run_dir / "manifest.json").read_text())
        except (OSError, json.JSONDecodeError):
            pass
    job_log = LOGS / f"{run_id}_{spec_name(task, 'smoke')}" / f"{task.method}_{s['dataset']}.out" \
        if run_id else None
    log_tail = _tail(job_log) or _tail(run_dir / "run.log" if run_dir else None) or exp_out[-4000:]
    status = status or man.get("status") or "error"
    error = (man.get("error") or "") if status != "timeout" else f"smoke run exceeded {timeout / 60:.0f} min"
    if status != "timeout" and not man:   # died before the pipeline wrote this run's manifest
        error = (f"scripts/tsad exp exited with rc={rc} and wrote no manifest for run_id={run_id}:\n"
                 + (_tail(job_log, 2000) + "\n" + exp_out[-2000:]).strip())
    if status not in ("success", "timeout") and not error:
        error = exp_out[-3000:]
    if status == "timeout" and warning:
        error += f" ({warning})"
    score = check_scores(run_dir, expected=len(s["curves"])) if run_dir else \
        {"ok": False, "n_files": 0, "lengths": {}, "problems": ["no run directory"]}
    if status == "success" and not score["ok"]:
        status, error = "failed", "score check failed: " + "; ".join(score["problems"])
    metrics = read_summary(run_dir)
    fclass = None
    if status != "success":
        fclass = "RESOURCE_EXECUTION" if status == "timeout" else \
            "ADAPTER_INTERFACE" if error.startswith("score check failed") else \
            classify_failure(error + "\n" + log_tail, task.method)
    failure = failure_details(error + "\n" + log_tail, task.method) if status != "success" else None
    res = {"n": n, "status": status, "run_id": run_id,
           "run_dir": (str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir))
           if run_dir else None,
           "epochs": ep if key else None, "epochs_key": key, "metrics_summary": metrics,
           "error": error[-4000:], "failure_class": fclass, "rc": rc, "source_hash": src_hash,
           "failure": failure,
           **({"warning": warning} if warning else {}),
           "allowed_scope": ALLOWED_SCOPE.get(fclass) if fclass else None,
           "log_tail": log_tail[-4000:], "score_check": score, "finished_at": now(),
           "exp_output": str(out_path.relative_to(task.dir))}
    for name in (f"smoke-{n:03d}.json", "smoke_latest.json"):
        (task.dir / "runs" / name).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    task.log("runner/smoke", **{k: res[k] for k in ("n", "status", "run_dir", "failure_class",
                                                     "metrics_summary", "score_check")},
             error=error[-1500:])
    return res


def latest_smoke(task: Task) -> dict | None:
    p = task.dir / "runs" / "smoke_latest.json"
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------------- eval
def evaluation_resources(evaluation: dict, gpus: str | None = None, *,
                         managed_gpu_processes: dict[str, int] | None = None,
                         strict_cuda: bool = False) -> dict:
    # Replaying scores calls EasyTSAD's metrics without importing the model.
    device = "cpu" if evaluation.get("recover_publication") is True else evaluation.get("compute_device", "auto")
    if strict_cuda and evaluation.get("recover_publication") is not True:
        device = "cuda"
    if device not in ("cpu", "cuda", "auto"):
        raise HarnessError("Evaluation compute_device must be cpu, cuda or auto")
    execution = {key: evaluation[key] for key in ("min_gpu_memory_mib", "preferred_gpus")
                 if key in evaluation and device != "cpu"}
    if managed_gpu_processes and device != "cpu":
        execution["managed_gpu_processes"] = managed_gpu_processes
    resources = discover_resources("cpu" if device == "cpu" else
                                   gpus if gpus is not None else evaluation.get("gpus", "auto"), **execution)
    resources["compute_device"] = device
    if device == "cuda" and not resources["gpus"]:
        raise HarnessError("Method requires CUDA but no CUDA device is available for evaluation")
    if device != "cpu" and execution.get("min_gpu_memory_mib", 0) > 0 and not resources["gpus"]:
        raise HarnessError("RESOURCE_EXECUTION (retryable): no GPU available to satisfy min_gpu_memory_mib="
                           f"{execution['min_gpu_memory_mib']}")
    return resources


def launch_eval(task: Task, gpus: str | None = None, *, datasets: list[str] | None = None,
                attempt_id: str | None = None, evaluation: dict | None = None,
                managed_gpu_processes: dict[str, int] | None = None) -> dict:
    """Start the full evaluation detached (`nohup`, new session); returns pid + log path."""
    cfg = load()
    progress_timeout = cfg.raw.get("budget", {}).get("evaluation_progress_timeout_s", 3600)
    if type(progress_timeout) is not int or progress_timeout < 0:
        raise ValueError("evaluation_progress_timeout_s must be a non-negative integer")
    effective = evaluation_config(task)
    effective.update(deepcopy(evaluation or {}))
    if datasets is not None:
        effective["datasets"] = list(datasets)
    strict_cuda = cfg["eval"].get("require_cuda_execution") is True
    resource_options = {}
    if strict_cuda:
        resource_options["strict_cuda"] = True
    if managed_gpu_processes:
        resource_options["managed_gpu_processes"] = managed_gpu_processes
    resources = evaluation_resources(effective, gpus, **resource_options)
    gpus = resources["gpus"]
    if effective.get("dataset_type") == "MTS" and PSM_VARIANT in effective["datasets"]:
        dataset_root = effective.get("dataset_dir", ROOT / "datasets")
        if not (Path(dataset_root) / "MTS" / PSM_VARIANT).is_dir():
            prepare_psm(dataset_root)
    spec = write_spec(task, "eval", evaluation=effective)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = task.dir / "runs" / f"eval-{ts}.out"
    cmd = ["nohup", str(TSAD), "exp", str(spec), "--methods", task.method, "--force",
           *(["--gpus", gpus] if gpus else [])]
    env = isolated_subprocess_env(cfg.network_env())
    env.update(CUDA_VISIBLE_DEVICES=gpus, UV_NO_SYNC="1", PYTHONUTF8="1")
    if strict_cuda and effective.get("recover_publication") is not True:
        env["TSAD_REQUIRE_CUDA"] = "1"
    if attempt_id:
        env["TSAD_ATTEMPT_ID"] = attempt_id
    with open(log_path, "w") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    info = {"pid": proc.pid, "log": str(log_path.relative_to(task.dir)), "spec": str(spec.relative_to(task.dir)),
            "argv": cmd, "cwd": ".",
            "gpus": gpus, "resources": resources, "started_at": now(),
            "datasets": list(effective["datasets"]), "evaluation": effective, "attempt_id": attempt_id,
            "commandVerified": True,
            "progressTimeoutSeconds": progress_timeout}
    from .scheduler import process_identity
    info["processIdentity"] = process_identity(proc.pid)
    task.set(eval=info)
    task.log("runner/eval_launch", cmd=cmd, **info)
    return info


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    try:  # reap our own zombie child, if any
        return os.waitpid(pid, os.WNOHANG) == (0, 0)
    except ChildProcessError:
        stat = Path(f"/proc/{pid}/stat")
        try:
            return not stat.read_text().split(") ")[-1].startswith("Z")
        except OSError:
            return False


def eval_alive(task: Task) -> bool:
    """True while the detached evaluation process recorded in state['eval'] is running."""
    info = task.state.get("eval") or {}
    if info.get("processIdentity"):
        from .scheduler import process_identity
        if process_identity(info.get("pid", 0)) != info["processIdentity"]:
            return False
    return _alive(info.get("pid"))


def eval_status(task: Task) -> dict:
    """Progress of the launched evaluation: per-dataset run status and overall state."""
    cfg = load()
    info = task.state.get("eval")
    if not info:
        return {"launched": False, "running": False, "done": False, "datasets": {}, "failed": []}
    effective = dict(cfg["eval"])
    effective.update(info.get("evaluation") or {})
    log_text = _tail(task.dir / info["log"], 200_000, strict_io=True)
    m = RUN_ID_RE.search(log_text)
    run_id = m.group(1) if m else None
    running = eval_alive(task)
    datasets = {}
    for d in (info.get("evaluation") or {}).get("datasets", info.get("datasets", effective["datasets"])):
        rd = find_run(task.method, effective["schema"], d, run_id=run_id,
                      attempt_id=info.get("attempt_id"), strict_io=True) if run_id or info.get("attempt_id") else None
        man = rd / "manifest.json" if rd else None
        if man and man.exists():
            mj = json.loads(man.read_text())
            error = (mj.get("error") or "")[-4000:]
            datasets[d] = {"status": mj.get("status"), "run_dir": str(rd.relative_to(ROOT)),
                           "manifest": str(man.relative_to(ROOT)),
                           "error": error,
                           "failure_class": classify_failure(error, task.method) if mj.get("status") != "success" else None,
                           "failure": failure_details(error, task.method) if mj.get("status") != "success" else None,
                           "diagnostics": mj.get("diagnostics", {}), "metrics_summary": read_summary(rd, manifest=mj),
                           **{key: mj[key] for key in ("config_hash", "score_dir", "all_path", "avg_path", "runtime_path",
                               "metric_keys", "n_curves_scored", "n_curves_evaluated", "total_curves", "partial",
                               "canonical_metrics_committed", "execution_phase", "first_score") if key in mj}}
        else:
            datasets[d] = {"status": "pending" if running else "missing"}
            if not running:
                child_log = LOGS / f"{run_id}_{spec_name(task, 'eval')}" / f"{task.method}_{d}.out" if run_id else None
                if child_log and child_log.is_file():
                    error = _tail(child_log, 4000)
                    datasets[d].update(log=str(child_log.relative_to(ROOT)), error=error,
                                       failure_class=classify_failure(error, task.method),
                                       failure=failure_details(error, task.method))
                else:
                    launcher_log = task.dir / info["log"]
                    error = log_text[-4000:]
                    datasets[d].update(log=str(launcher_log.relative_to(ROOT)), error=error,
                                       failure_class=classify_failure(error, task.method),
                                       failure=failure_details(error, task.method))
    failed = [d for d, v in datasets.items() if v["status"] != "success"]
    completed_children = {match[2] for match in re.finditer(
        r"^  (?:done|FAILED)\s+(\S+)\s+(\S+)\s+(?:\[|\()", log_text, re.MULTILINE)
        if match[1] == task.method and match[2] in datasets}
    return {"launched": True, "running": running, "run_id": run_id, "pid": info.get("pid"),
            "log": info["log"], "datasets": datasets,
            "schema": effective["schema"], "dataset_type": effective.get("dataset_type"),
            "done": not running and bool(datasets) and not failed,
            "failed": [] if running else failed, "completed_children": sorted(completed_children),
            "log_tail": log_text[-1500:]}


# ------------------------------------------------------------ classification
def publication_failure(result: dict) -> bool:
    error = result.get("error") or ""
    return result.get("status") != "success" and (result.get("execution_phase") == "publication"
        or ("export_lock" in error and "pipeline/export.py" in error))


_RESOURCE = re.compile(
    r"CUDA out of memory|OutOfMemoryError|\bMemoryError\b|CUDA error: out of memory|"
    r"No space left on device|\bKilled\b|signal 9|TimeoutExpired|timed out|exceeded \d+ min|"
    r"CUBLAS_STATUS_ALLOC_FAILED|cuDNN error: CUDNN_STATUS_(NOT_SUPPORTED|ALLOC_FAILED)|"
    r"Too many open files|Interrupted by signal|DataLoader worker .* killed", re.I)
_ENV = re.compile(
    r"No matching distribution|Failed to (build|download|resolve)|uv failed|"
    r"not registered in envs/registry\.toml|undefined symbol|GLIBC|libcu\w+\.so|"
    r"CUDA driver version is insufficient|no kernel image is available|"
    r"CUDA required but unavailable in the method environment|"
    r"Torch not compiled with CUDA|module '(numpy|torch|scipy|pandas|sklearn)' has no attribute|"
    r"requires a different Python", re.I)
_MISSING_MOD = re.compile(r"(?:ModuleNotFoundError|ImportError): No module named '([\w.]+)'")
_CANNOT_IMPORT = re.compile(r"ImportError: cannot import name '\w+' from '([\w.]+)'")
_FRAME = re.compile(r'File "([^"]+)", line \d+')
_ADAPTER_MSG = re.compile(
    r"NotImplementedError|anomaly_score|test_phase|train_valid_phase|TSData|CUDA training required|"
    r"operands could not be broadcast|length of (scores|labels)|"
    r"score.*(shape|length)|(shape|length).*score|unexpected keyword argument|"
    r"missing \d+ required positional argument", re.I)
_ALGO_MSG = re.compile(
    r"shapes cannot be multiplied|size mismatch|Expected .* dimension|"
    r"must match the size|out of bounds|index \d+ is out of|RuntimeError: Given groups|"
    r"element 0 of tensors does not require grad|ZeroDivisionError|LinAlgError", re.I)


def classify_failure(text: str, method: str) -> str:
    """Heuristic failure type from a traceback / run log (see FAILURE_CLASSES)."""
    if not text.strip():
        return "UNKNOWN"
    if _RESOURCE.search(text):
        return "RESOURCE_EXECUTION"
    for rx in (_MISSING_MOD, _CANNOT_IMPORT):
        for mod in rx.findall(text):
            top = mod.split(".")[0]
            if top == "EasyTSAD" or (method and (mod == method or mod.startswith(method + "."))):
                return "ADAPTER_INTERFACE"   # wrong layout / relative import of the method itself
            return "ENVIRONMENT"
    if _ENV.search(text):
        return "ENVIRONMENT"
    frames = _FRAME.findall(text)
    mdir = f"/Methods/{method}/"
    own = [f for f in frames if mdir in f]
    if own:
        relative = own[-1].split(mdir, 1)[1]
        return "ADAPTER_INTERFACE" if relative in (f"{method}.py", "__init__.py") else "ALGORITHM_IMPLEMENTATION"
    if frames and re.search(r"/EasyTSAD/(TrainingSchema|Evaluations|DataFactory|Controller)/", frames[-1]):
        return "ADAPTER_INTERFACE"
    if _ADAPTER_MSG.search(text):
        return "ADAPTER_INTERFACE"
    if _ALGO_MSG.search(text):
        return "ALGORITHM_IMPLEMENTATION"
    return "UNKNOWN"


_RESOURCE_KINDS = (
    ("cuda_oom", re.compile(r"CUDA out of memory|CUDA error: out of memory|"
                             r"torch\.(?:cuda\.)?OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|"
                             r"CUDNN_STATUS_(?:NOT_SUPPORTED|ALLOC_FAILED)", re.I)),
    ("storage_exhausted", re.compile(r"No space left on device|disk quota exceeded", re.I)),
    ("timeout", re.compile(r"TimeoutExpired|timed out|exceeded \d+ min|\[timeout after", re.I)),
    ("process_terminated", re.compile(r"\bKilled\b|signal 9|Interrupted by signal", re.I)),
    ("io_limit", re.compile(r"Too many open files|DataLoader worker .* killed", re.I)),
)


def failure_details(text: str, method: str = "") -> dict:
    """Return stable, machine-readable failure information for user reports.

    ``classify_failure`` remains the repair-routing API.  This companion adds
    a narrow resource kind and recovery hint so CLI/API consumers do not need
    to parse traceback text themselves.  It intentionally carries no machine
    or scheduler identity.
    """
    text = str(text or "")
    failure_class = classify_failure(text, method)
    details = {
        "class": failure_class,
        "category": {"RESOURCE_EXECUTION": "resource", "ENVIRONMENT": "environment",
                      "ADAPTER_INTERFACE": "adapter", "ALGORITHM_IMPLEMENTATION": "algorithm",
                      "UNKNOWN": "unknown"}.get(failure_class, "unknown"),
        "retryable": failure_class == "RESOURCE_EXECUTION",
    }
    for kind, pattern in _RESOURCE_KINDS:
        if pattern.search(text):
            details["kind"] = kind
            details["action"] = {
                "cuda_oom": "retry_with_more_memory",
                "storage_exhausted": "free_storage_and_retry",
                "timeout": "retry_with_more_time",
                "process_terminated": "retry_after_resource_check",
                "io_limit": "retry_with_fewer_workers",
            }[kind]
            break
    if failure_class == "RESOURCE_EXECUTION" and "kind" not in details:
        details.update(kind="resource_limit", action="retry_when_resources_available")
    return details


# ------------------------------------------------------------------- checks
def _run(cmd: list[str], timeout: float) -> tuple[int, str]:
    """Run a command in its own session with a timeout; returns (returncode, output)."""
    # The controller already installed the method environment. Check what is
    # actually installed instead of letting uv repair or replace it mid-check.
    env = {**isolated_subprocess_env(load().network_env()), "UV_NO_SYNC": "1"}
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                            start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        _killpg(proc)
        return -9, (proc.communicate()[0] or "") + f"\n[timeout after {timeout:.0f}s]"


def import_check(method: str, timeout: float = 900) -> tuple[bool, str]:
    """Import EasyTSAD.Methods.<M>.<M> inside the method's env (via `scripts/tsad run`)."""
    code = ("import EasyTSAD.Controller, importlib; "
            f"importlib.import_module('EasyTSAD.Methods.{method}.{method}')")
    method_dir = load().methods_dir / method
    upstream = method_dir / "upstream"
    # Official repositories are frequently vendored without installation
    # metadata.  Put the method root and its embedded upstream package on the
    # child interpreter's import path for the real smoke test and evaluation.
    paths = [str(method_dir), str(upstream)] if upstream.is_dir() else [str(method_dir)]
    prefix = os.pathsep.join(paths)
    command = ["env", f"PYTHONPATH={prefix}" + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
               "python", "-c", code]
    rc, out = _run([str(TSAD), "run", method, "--", *command], timeout)
    return rc == 0, out[-4000:]


def check_method(task: Task, timeout: float = 900) -> dict:
    """Import only this method inside its registered environment."""
    env = method_env(task.method)
    if env is None:
        return {"ok": False, "env": None, "lines": [],
                "error": f"{task.method} is not registered in envs/registry.toml"}
    ok, out = import_check(task.method, timeout)
    lines = [f"ok     {task.method}"] if ok else [f"FAIL   {task.method}"]
    res = {"ok": ok, "env": env, "lines": lines}
    if not ok:
        res["error"] = out[-3000:]
    return res


__all__ = ["method_env", "write_spec", "discover_resources", "run_smoke", "latest_smoke", "launch_eval", "eval_status",
           "classify_failure", "failure_details", "check_scores", "read_summary", "check_method", "import_check", "find_run", "epochs_key", "epochs_claim", "non_iterative",
           "source_hash", "eval_alive", "ALLOWED_SCOPE",
           "FAILURE_CLASSES"]
