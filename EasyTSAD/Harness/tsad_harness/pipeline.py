"""Fixed TSAD workflow; model turns are limited to artifact-producing workers."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from LiveLeaderBoard.pipeline.dataset_variants import PSM_VARIANT, variant_metadata

from . import papers, report, runner, workers, fast_probe
from .domain import State, advance
from .diagnostic import packet_from_findings
from .agent import run_agent
from .config import HarnessError, ROOT, load
from .task import Phase, Status, Task, now


class UnsupportedPaper(HarnessError):
    """No supported source or benchmark protocol is available."""


# Auditable fallbacks for classical methods whose upstream repository is
# unavailable.  The adapter remains method-owned and records the public API
# and documentation used by Verify.
ALTERNATIVE_SOURCES = {
    "Isolation_Forest": {"name": "scikit-learn", "import_path": "sklearn.ensemble.IsolationForest",
                          "docs_url": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html"},
    "EIF": {"name": "scikit-learn", "import_path": "sklearn.ensemble.ExtraTreesRegressor",
            "docs_url": "https://scikit-learn.org/stable/modules/classes.html#module-sklearn.ensemble"},
    "Series2Graph": {"name": "scikit-learn", "import_path": "sklearn.neighbors.NearestNeighbors",
                     "docs_url": "https://scikit-learn.org/stable/modules/neighbors.html"},
    "DAGMM": {"name": "scikit-learn", "import_path": "sklearn.mixture.GaussianMixture",
              "docs_url": "https://scikit-learn.org/stable/modules/mixture.html"},
}


def alternative_source(task: Task) -> dict | None:
    source = ALTERNATIVE_SOURCES.get(task.method)
    if not source:
        return None
    record = {"supported": True, "source_type": "library", "selection": "audited_alternative",
              "library": {**source, "reason": "official repository unavailable after transport retries"},
              "evidence": [{"source": source["docs_url"], "checked_at": now()}],
              "compatibility": {"supported": True, "task_type": "time_series_anomaly_detection",
                                 "dataset_types": ["UTS"], "schemas": ["naive"],
                                 "reason": "controlled adapter around the documented public estimator"}}
    _write_json(workers.layout(task)["source"], record)
    task.log("source/alternative", **record["library"])
    return record


# Public benchmark defaults.  A generated plan records these names explicitly
# even when a method declares support before its datasets are prepared locally.
DEFAULT_UTS_DATASETS = ("NAB", "TODS", "AIOPS", "WSD", "Yahoo", "UCR")
DEFAULT_MTS_DATASETS = ("MSL", "PSM", "SMAP", "SMD", "SWaT")


def evaluation_plan(task: Task, *, refresh=False, persist=True) -> list[dict]:
    saved = task.state.get("evaluation_plan")
    source = _read_json(workers.layout(task)["source"])
    interface_path = workers.layout(task)["interface"]
    interface = {}
    if interface_path.is_file():
        import yaml
        interface = yaml.safe_load(interface_path.read_text()) or {}
    compatibility = {**(source.get("compatibility") or {}), **(interface.get("compatibility") or {})}
    unsupported_inputs = set(compatibility.get("required_modalities") or []) - {"numeric"}
    dataset_root = ROOT / "datasets"
    prepared = {}
    if directory := compatibility.get("dataset_dir"):
        dataset_root = (ROOT / directory).resolve()
        if not dataset_root.is_relative_to((ROOT / "datasets").resolve()):
            raise HarnessError("Prepared benchmark inputs must be under the datasets directory")
        for dtype in compatibility.get("dataset_types") or []:
            group = dataset_root / dtype
            if not group.is_dir():
                continue
            prepared[dtype] = []
            for path in sorted(group.iterdir()):
                if not path.is_dir() or path.name.startswith("."):
                    continue
                variant = variant_metadata(dataset_root, dtype, path.name)
                if not unsupported_inputs - set((variant or {}).get("modalities") or []):
                    prepared[dtype].append(path.name)
    if unsupported_inputs and not any(prepared.values()):
        raise UnsupportedPaper("EasyTSAD's prepared datasets do not provide required modalities: "
                               + ", ".join(sorted(unsupported_inputs)))
    if compatibility.get("supported") is False or compatibility.get("task_type", "time_series_anomaly_detection") != "time_series_anomaly_detection":
        raise UnsupportedPaper(compatibility.get("reason") or "Not compatible with EasyTSAD time-series anomaly detection")

    def ensure_modalities(plans):
        if unsupported_inputs:
            for plan in plans:
                plan_root = (ROOT / plan.get("dataset_dir", "datasets")).resolve()
                for dataset in plan["datasets"]:
                    if plan_root != dataset_root or dataset not in prepared.get(plan["dataset_type"], []):
                        raise UnsupportedPaper(f"{dataset} does not provide all required modalities")
        return plans

    if saved and not refresh:
        return ensure_modalities(saved)
    legacy_plans = task.state.get("benchmark_plans") or []
    verified_mts = compatibility.get("mts_input_layout") == "time_channels"
    if legacy_plans and not verified_mts:
        return ensure_modalities(legacy_plans)
    defaults = dict(load()["eval"])
    if task.spec.get("evaluation"):
        plans = [{**defaults, **task.spec["evaluation"]}]
    elif not compatibility.get("dataset_types"):
        previous = task.dir / "runs/eval.toml"
        if previous.is_file() and not refresh:
            import tomllib
            defaults.update(tomllib.loads(previous.read_text()))
        plans = [defaults]
    else:
        plans = []
        for dtype in compatibility["dataset_types"]:
            schemas = compatibility.get("schemas") or ["mts" if dtype == "MTS" else "naive"]
            directory = dataset_root / dtype
            if compatibility.get("dataset_dir"):
                datasets = prepared.get(dtype, [])
            elif dtype == "MTS" and verified_mts:
                datasets = list(defaults.get("mts_datasets") or DEFAULT_MTS_DATASETS)
            elif dtype == defaults.get("dataset_type", "UTS"):
                datasets = list(defaults.get("datasets") or DEFAULT_UTS_DATASETS)
            else:
                datasets = sorted(path.name for path in directory.iterdir()
                                  if path.is_dir() and not path.name.startswith(".")) if directory.is_dir() else []
            if dtype == "MTS" and not datasets:
                datasets = list(defaults.get("mts_datasets") or DEFAULT_MTS_DATASETS)
            if dtype == "MTS":
                if PSM_VARIANT in datasets:
                    variant = variant_metadata(directory.parent, dtype, PSM_VARIANT)
                    if variant["base_dataset"] in datasets:
                        datasets.remove(variant["base_dataset"])
                elif "PSM" in datasets and (directory / "PSM/AllInOne/train.npy").is_file():
                    datasets[datasets.index("PSM")] = PSM_VARIANT
            if not datasets:
                raise HarnessError(f"No prepared {dtype} datasets are available")
            # The published benchmark uses MTS for multivariate in-domain
            # experiments and the UTS protocols for collections of series.
            applicable = ("mts",) if dtype == "MTS" else ("naive", "all_in_one", "zero_shot")
            for schema in applicable:
                if schema in schemas:
                    plan = {**defaults, "dataset_type": dtype, "schema": schema, "datasets": datasets}
                    if compatibility.get("dataset_dir"):
                        plan["dataset_dir"] = str(dataset_root)
                    if compatibility.get("internal_validation"):
                        plan["global_cfg"] = {"DatasetSetting": {"valid_proportion": 0.0}}
                    if dtype == "MTS" and verified_mts:
                        plan["mts_input_layout"] = "time_channels"
                        if overrides := (interface.get("evaluation") or {}).get("mts_hparams"):
                            plan["overrides"] = {task.method: {"hparams_by_dataset": overrides}}
                    plans.append(plan)
            for plan in saved or []:
                if (plan.get("schema") == "zero_shot_cross_ds" and plan.get("dataset_type") == dtype
                        and "zero_shot_cross_ds" in schemas and plan.get("src_datasets") and plan.get("dst_datasets")):
                    plans.append(plan.copy())
        if not plans:
            raise UnsupportedPaper("No supported benchmark protocol has a configured dataset split")
    if legacy_plans and verified_mts:
        # Adopt the newly verified MTS path, while retaining historical UTS protocols.
        plans = [plan for plan in plans if plan["schema"] == "mts"] + [
            dict(plan) for plan in legacy_plans if plan["schema"] != "mts"]
    for plan in ensure_modalities(plans):
        plan["compute_device"] = compatibility.get("compute_device", "auto")
        if compatibility.get("curve_independent") is True:
            plan["curve_independent"] = True
    if persist:
        task.set(evaluation_plan=plans)
    return plans


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _files(directory: Path):
    for path in sorted(directory.rglob("*")):
        if any(part in (".git", "__pycache__", ".venv", "venv") for part in path.relative_to(directory).parts):
            continue
        if path.is_file() and path.suffix not in (".pyc", ".pyo"):
            yield path


def fetch_paper(task: Task) -> dict:
    """Download text for discovery; cloning waits for the fetcher's decision."""
    task.method_dir.mkdir(parents=True, exist_ok=True)
    canonical = task.method_dir / "paper"
    compatibility = task.dir / "paper"
    if compatibility.exists() and not compatibility.is_symlink():
        if not canonical.exists():
            compatibility.rename(canonical)
        elif not any(compatibility.iterdir()):
            compatibility.rmdir()
        else:
            raise HarnessError("Conflicting paper directories require inspection before migration")
    canonical.mkdir(parents=True, exist_ok=True)
    if not compatibility.exists():
        compatibility.symlink_to(os.path.relpath(canonical, compatibility.parent), target_is_directory=True)
    meta_path = canonical / "meta.json"
    rec = dict(task.spec.get("paper") or {})
    if meta_path.exists():
        cached = _read_json(meta_path)
        if cached.get("pdf") or all(cached.get("paper", {}).get(key) == rec.get(key)
                                    for key in ("pdf_url", "pdf_path", "url")):
            return cached
    try:
        meta = papers.fetch_to(task.method_dir, rec, code_url=task.spec.get("code_url", ""), clone_code=False)
    except Exception as error:
        # A title or project URL may not name a PDF yet. Discovery belongs to
        # the FETCH worker, so missing material must not prevent its first turn.
        meta = {"paper": rec, "errors": [str(error)],
                "code": {"url": task.spec.get("code_url", "")}, "discovery_pending": True}
    def relative_paths(value):
        if isinstance(value, dict):
            return {key: relative_paths(item) for key, item in value.items()}
        if isinstance(value, list):
            return [relative_paths(item) for item in value]
        if isinstance(value, str) and value.startswith("/"):
            candidate = Path(value)
            if candidate.resolve().is_relative_to(ROOT.resolve()):
                return workers.relative(candidate)
        return value
    meta = relative_paths(meta)
    _write_json(meta_path, meta)
    empty_code = task.method_dir / "code"
    if empty_code.is_dir() and not any(empty_code.iterdir()):
        empty_code.rmdir()
    return meta


def use_supplied_source(task: Task, meta: dict) -> bool:
    """Record a usable paper/repository pair without asking a model to select it."""
    url = papers.repository_url(task.spec.get("code_url", ""))
    if not url or not meta.get("pdf"):
        return False
    repository = url.lower().split("/tree/", 1)[0]
    # Repositories cited in the PDF can be baselines or dependencies. Only
    # explicit paper metadata can conflict with the supplied implementation.
    cited = {link.lower().split("/tree/", 1)[0] for link in meta.get("paper", {}).get("code_urls", [])}
    if cited and repository not in cited:
        task.log("source/link_conflict", supplied=url, candidates=sorted(cited))
        return False
    _write_json(workers.layout(task)["source"], {
        "supported": True,
        "repository_url": url,
        "paper": meta["paper"],
        "evidence": ["Explicitly supplied official repository", workers.relative(task.method_dir / "paper/meta.json")],
        "selection": "supplied_links",
    })
    return True


def prepare_source(task: Task) -> dict:
    """Clone/copy official source into method/upstream, preserving the adapter."""
    record = workers.layout(task)["source"]
    discovery = _read_json(record)
    upstream = task.method_dir / "upstream"
    if discovery.get("supported") is False:
        reason = str(discovery.get("reason") or (discovery.get("compatibility") or {}).get("reason") or "")
        if re.search(r"\b(?:HTTP\s+502|HTTP\s+5\d\d|gateway|timeout|connection)\b", reason, re.I):
            raise papers.SourceFetchError(reason)
        fallback = alternative_source(task)
        if fallback:
            return fallback
    if discovery.get("supported") is False:
        raise UnsupportedPaper(discovery.get("reason") or "No official repository is available")
    compatibility = discovery.get("compatibility") or {}
    if compatibility.get("supported") is False or compatibility.get("task_type", "time_series_anomaly_detection") != "time_series_anomaly_detection":
        raise UnsupportedPaper(compatibility.get("reason") or "Repository does not implement compatible time-series anomaly detection")
    library = workers.library_source(discovery)
    if library:
        result = {**discovery, "at": now(), "selection": "documented_library"}
        _write_json(record, result)
        task.log("source/library", **library)
        return result
    selected_paper = discovery.get("paper")
    if selected_paper:
        if not isinstance(selected_paper, dict):
            raise HarnessError("FETCH source.paper must be a structured paper record")
        # The Agent selects URLs; only this script downloads and extracts them.
        meta_path = task.method_dir / "paper/meta.json"
        meta = _read_json(meta_path)
        rec = papers.record(**{**task.spec.get("paper", {}), **selected_paper})
        pdf_source = rec.get("pdf_url") or rec.get("pdf_path")
        if not meta.get("pdf") and meta.get("paper_download_attempted") != pdf_source:
            if rec.get("pdf_url") or rec.get("pdf_path"):
                try:
                    fetched = papers.fetch_to(task.method_dir, rec,
                        code_url=discovery.get("repository_url", ""), clone_code=False)
                except HarnessError as error:
                    meta.setdefault("errors", []).append(str(error))
                    meta["paper_download_attempted"] = rec.get("pdf_url") or rec.get("pdf_path")
                    _write_json(meta_path, meta)
                    task.log("paper/download_failed", error=str(error))
                    fetched = meta
                for section in ("pdf", "markdown"):
                    if fetched.get(section, {}).get("path"):
                        fetched[section]["path"] = workers.relative(Path(fetched[section]["path"]))
                if fetched.get("paper", {}).get("pdf_path"):
                    fetched["paper"]["pdf_path"] = workers.relative(Path(fetched["paper"]["pdf_path"]))
                _write_json(meta_path, fetched)
    if discovery.get("commit") and upstream.is_dir():
        if re.fullmatch(r"[0-9a-fA-F]{40}", discovery["commit"]):
            return discovery
        raise papers.SourceFetchError("Existing upstream checkout has no verified commit")
    meta = _read_json(task.dir / "paper/meta.json")
    code = meta.get("code") or {}
    url = discovery.get("repository_url") or task.spec.get("code_url") or code.get("url")
    if not url:
        raise UnsupportedPaper("No verified official repository is available")
    if not discovery.get("repository_url"):
        raise HarnessError("Official source must be identified by the FETCH worker before cloning")
    source = Path(code["dir"]) if code.get("dir") else None
    if source and not source.is_absolute():
        source = ROOT / source
    if upstream.is_dir() and (upstream / ".git").exists():
        if os.environ.get("TSAD_SKIP_GIT") == "1":
            raise papers.SourceFetchError("Existing checkout lacks a recorded revision and Git is disabled")
        official = subprocess.run(["git", "-C", str(upstream), "remote", "get-url", "origin"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        selected = papers.repository_url(url).split("/tree/", 1)[0]
        if not selected or papers.repository_url(official).lower() != selected.lower():
            raise HarnessError("Existing upstream belongs to a different repository")
        code = {"url": url, "commit": subprocess.run(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                    capture_output=True, text=True, check=True).stdout.strip()}
        source = upstream
    elif source is None or not source.is_dir() or code.get("url") != url:
        code = papers.clone(url, task.dir / "code", revision=discovery.get("commit"))
        source = Path(code["dir"])
    if upstream.exists() and not any(upstream.iterdir()):
        upstream.rmdir()
    if not upstream.exists():
        shutil.move(str(source), str(upstream))
    # Refuse to treat an unrelated populated tree as this repository.
    elif not discovery.get("commit") and source != upstream:
        raise HarnessError("Unrecorded upstream directory exists; inspect before replacing official source")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", code.get("commit") or ""):
        raise papers.SourceFetchError("Could not determine the upstream Git commit")
    files = sum(1 for path in _files(upstream))
    result = {**discovery, "at": now(), "supported": True, "repository_url": url,
              "commit": code.get("commit"), "upstream": workers.relative(upstream),
              "file_count": files}
    _write_json(record, result)
    task.log("source/staged", url=url, commit=result["commit"], files=files)
    return result


def snapshot_implementation(task: Task) -> dict:
    path = task.method_dir / "config.toml"
    result = {"at": now(), "config_text": path.read_text() if path.exists() else "",
              "environment": runner.method_env(task.method), "source_hash": runner.source_hash(task.method_dir)}
    _write_json(task.dir / "runs/implementation.json", result)
    return result


def handoff(task: Task) -> dict:
    paths = workers.layout(task)
    upstream = task.method_dir / "upstream"
    library = workers.library_source(_read_json(paths["source"]))
    result = {"source": workers.relative(upstream if upstream.is_dir() and not library else task.method_dir),
              "artifacts": {key: workers.relative(value) for key, value in paths.items()},
              "environment": workers.relative(task.method_dir / "environment"),
              "environment_name": runner.method_env(task.method),
              "legacy_integration": not (upstream.is_dir() or library),
              "human_corrections": task.read_jsonl(task.dir / "corrections.jsonl"),
              "errors": task.state.get("implementation_errors", [])}
    if library:
        result["library"] = library
    _write_json(task.dir / "handoff.json", result)
    return result


def phase_prompt(task: Task, phase: Phase) -> str:
    if phase not in (Phase.IMPLEMENT, Phase.DIAGNOSE):
        raise ValueError(f"{phase} is not an implementation/diagnosis worker phase")
    return workers.prompt(task, "implementer" if phase is Phase.IMPLEMENT else "diagnoser", handoff(task))


def install_environment(task: Task, **kwargs) -> dict:
    from .environments import install
    return install(task, **kwargs)


def failure_category(error: str, method: str = "") -> str:
    if runner.publication_failure({"error": error}):
        return "publication"
    from . import agent as _agent
    if _agent.is_shared_transport_failure(error):
        return "transport"
    kind = runner.classify_failure(error, method)
    return {"ENVIRONMENT": "environment", "RESOURCE_EXECUTION": "resource"}.get(kind, "execution")


def evaluation_findings(state: dict) -> list[dict]:
    """Deterministic trigger: actual failures and explicitly abnormal scores only."""
    findings = []
    if not state.get("launched", True) or not state.get("datasets"):
        findings.append({"category": "execution", "message": "Evaluation produced no dataset runs", "evidence": [{"file": state.get("log", ""), "error": state.get("log_tail", "")} ]})
    for dataset, result in state.get("datasets", {}).items():
        if result.get("status") != "success":
            category = "publication" if runner.publication_failure(result) else failure_category(result.get("error", ""))
            findings.append({"category": category, "message": f"{dataset}: {result.get('status')}",
                             "evidence": [{"file": result.get("manifest") or result.get("log") or result.get("run_dir", ""),
                                           "error": result.get("error", "")} ]})
        diagnostics = result.get("diagnostics") or {}
        # The runner reads actual arrays/manifests. Never infer failure from a
        # merely low metric or the scientific validity of a method.
        for key in ("nonfinite", "empty", "wrongshape", "constant", "all_zero", "core_f1_zero"):
            value = diagnostics.get(key)
            if value:
                findings.append({"category": "score_anomaly", "message": f"{dataset}: {key}",
                                 "evidence": [{"file": result.get("manifest") or result.get("run_dir", ""), "diagnostic": key, "details": value}]})
    return findings


def audit_evaluations(results: dict) -> list[dict]:
    """Read-only audit of retained evaluation manifests before publication."""
    from .verify import audit
    findings = []
    for name, result in (results or {}).items():
        if not isinstance(result, dict) or result.get("status") != "success" or not result.get("manifest"):
            continue  # Legacy and fixture results may have no retained manifest.
        path = (ROOT / result["manifest"]).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            findings.append({"category": "audit", "result_key": name, "message": f"{name}: manifest outside repository",
                             "evidence": [{"error": "Manifest path is outside repository"}]})
            continue
        outcome = audit(path)
        # Benchmark verification reports overall incomplete until metric
        # recomputation exists; use its independent integrity verdict here.
        verdict = outcome.get("integrity_status", outcome.get("status"))
        if verdict not in {"passed", "partial"}:
            findings.append({"category": "audit", "result_key": name, "message": f"{name}: audit {verdict}",
                             "evidence": [{"file": str(path.relative_to(ROOT.resolve())),
                                           "error": "; ".join(outcome.get("issues") or [])}]})
    return findings


def diagnostic_packet(task, findings):
    return packet_from_findings(findings, [workers.relative(p) for p in workers.write_paths(task, "diagnoser")]).as_dict()


def _call(task: Task, role: str, context=None):
    retries = int(load()["budget"].get("max_transient_resumes", 3))
    for attempt in range(retries + 1):
        result = run_agent(task, workers.prompt(task, role, context), label=role, role=role)
        if result.ok:
            return workers.validate(task, role)
        if attempt >= retries or not any(marker in result.error for marker in ("TRANSPORT", "TIMEOUT", "RATE_LIMIT", "SERVER", "PI_AI_ERROR", "ECONNRESET")):
            raise HarnessError(f"{role}: {result.reason}: {result.error[-2000:]}")


def _agent_phase(task: Task, phase: Phase):
    """Compatibility entrypoint for callers using the local pipeline."""
    _call(task, "implementer", handoff(task))
    workers.validate(task, "implementer")
    check = runner.check_method(task)
    if not check.get("ok"):
        finding = {"category": failure_category(check.get("error", ""), task.method),
                   "message": "Method import failed", "evidence": [check]}
        task.set(phase=Phase(advance(State("IMPLEMENT"), "failure").phase), status=Status.READY,
                 implementation_errors=[check], evaluation_findings=[finding])
        return
    snapshot_implementation(task)
    task.set(phase=Phase(advance(State("IMPLEMENT"), "success").phase), status=Status.READY, eval=None)


def step(task: Task, *, gpus: str | None = None) -> None:
    if task.status in (Status.AWAITING_HUMAN, Status.FAILED, Status.DONE):
        return
    phase = task.phase
    if phase is Phase.FETCH:
        try:
            workers.validate(task, "fetcher")
        except (HarnessError, ValueError, OSError):
            meta = fetch_paper(task)
            if not use_supplied_source(task, meta):
                _call(task, "fetcher", {"paper_metadata": meta})
        prepare_source(task)
        task.set(phase=Phase(advance(State("FETCH"), "success").phase), status=Status.READY)
    elif phase in (Phase.RESEARCH, Phase.EVIDENCE):
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(_call, task, role) for role in ("hyperparameters", "interface", "environment")]
            for future in futures:
                future.result()
        install_environment(task)
        task.set(phase=Phase(advance(State("RESEARCH"), "success").phase), status=Status.READY)
    elif phase is Phase.IMPLEMENT:
        _agent_phase(task, phase)
    elif phase is Phase.FAST_PROBE:
        result = fast_probe.run_fast_probe(task)
        action = advance(State("FAST_PROBE"), "success" if result["status"] == "PASS" else "failure")
        category = {"ENV_FAILURE": "environment", "MISSING_PARAM": "params"}.get(result["status"], "execution")
        findings = [] if result["status"] == "PASS" else [{"category": category, "message": "Fast probe failed", "evidence": [result]}]
        task.set(phase=Phase(action.phase), status=Status.READY, fast_probe=result,
                 evaluation_findings=findings, implementation_errors=findings, diagnostic_packet=None)
    elif phase is Phase.SMOKE:
        task.set(phase=Phase.EVALUATE, status=Status.READY)
    elif phase is Phase.EVALUATE:
        if not task.state.get("eval"):
            try:
                info = runner.launch_eval(task, gpus)
            except HarnessError as error:
                if "RESOURCE_EXECUTION (retryable)" not in str(error):
                    raise
                task.set(waiting_resources=True, reason=str(error))
                return
            task.set(status=Status.RUNNING, eval=info)
            return
        state = runner.eval_status(task)
        if state.get("running"):
            return
        findings = evaluation_findings(state)
        action = advance(State("EVALUATE"), "failure" if findings else "success")
        task.set(phase=Phase(action.phase), status=Status.READY,
                 evaluation_findings=findings, evaluation_failed=not state.get("done"),
                 audit_results=state.get("datasets", {}), diagnostic_packet=None, eval=None)
    elif phase is Phase.DIAGNOSE:
        diagnosis = _call(task, "diagnoser", {"findings": task.state.get("evaluation_findings"),
                                             "implementation_errors": task.state.get("implementation_errors"),
                                             "diagnostic_packet": task.state.get("diagnostic_packet")})
        diagnostic_path = task.method_dir / "reproduction/diagnostics.jsonl"
        with open(diagnostic_path, "a") as stream:
            stream.write(json.dumps({"at": now(), **diagnosis}, ensure_ascii=False) + "\n")
        repairs = task.counter("eval_repairs")
        action = advance(State("DIAGNOSE", repairs, int(load()["budget"]["max_repair_rounds"]),
                               bool(task.state.get("evaluation_failed") or task.state.get("implementation_errors"))),
                         "repair" if diagnosis["action"] == "repair" else "report_only")
        if action.consume_repair:
            task.bump("eval_repairs")
            task.set(phase=Phase(action.phase), status=Status.READY, implementation_errors=[diagnosis])
        elif action.status == "failed":
            task.set(status=Status.FAILED, reason="No evidenced repair or repair budget exhausted")
        else:
            task.set(phase=Phase(action.phase), status=Status.READY)
    elif phase is Phase.REPORT:
        findings = audit_evaluations(task.state.get("audit_results", {}))
        if findings:
            action = advance(State("REPORT"), "audit_reject")
            task.set(phase=Phase(action.phase), status=Status.READY, evaluation_findings=findings,
                     evaluation_failed=True, diagnostic_packet=diagnostic_packet(task, findings))
            return
        benchmark = report.finalize(task)
        task.set(phase=Phase(advance(State("REPORT"), "success").phase), status=Status.DONE, report=workers.relative(task.method_dir / "README.md"),
                 benchmark=workers.relative(Path(benchmark)))


def run(task: Task, *, until: Phase | None = None, wait: bool = True, gpus: str | None = None,
        poll_s: int = 60) -> Task:
    with task.lock():
        task.reload()
        if task.phase in (Phase.EVIDENCE, Phase.SMOKE):
            task.set(phase=task.phase.next, status=Status.READY)
        while True:
            task.reload()
            if until is not None and task.phase is until:
                return task
            before = task.phase, task.status
            try:
                step(task, gpus=gpus)
            except Exception as error:
                with contextlib.suppress(Exception):
                    task.reload()
                task.log("pipeline/error", step=before[0].value, error=repr(error), traceback=traceback.format_exc())
                task.set(status=Status.FAILED, reason=f"{before[0].value}: {error}"[:1200])
                return task
            if task.status in (Status.AWAITING_HUMAN, Status.FAILED, Status.DONE):
                return task
            if task.phase is Phase.EVALUATE and task.status is Status.RUNNING:
                if not wait:
                    return task
                time.sleep(poll_s)
            elif (task.phase, task.status) == before:
                if wait and task.state.get("waiting_resources"):
                    time.sleep(poll_s)
                else:
                    return task
