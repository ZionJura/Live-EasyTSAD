"""Export validated portable method artifacts and import them without running models."""
from __future__ import annotations

import contextlib
import fcntl
import getpass
import gzip
import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import tarfile
import tempfile
import tomllib
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from .config import ROOT, HarnessError, load
from .store import Store, identity
from .task import ID_RE, Task, _dump_toml, now
from .config import runtime_scratch
from .verify import audit
from .verify_artifacts import AuditError, json_object

SCHEMA_VERSION = 1
DATASET = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
DIGEST = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){0,3}")
MAX_MEMBER = 1 << 30
MAX_TOTAL = 4 << 30
MAX_TEXT = 5_000_000
PRIVATE_FIELD = re.compile(r"\b(?:source[_-]?host|host[_-]?name|user[_-]?name|ip[_-]?address)\b", re.I)
LOCAL_PATH = re.compile(
    r"""(?<![\w./:])(?:file://[^\s"'<>]*|~[/\\][^\s"'<>]+|[A-Za-z]:[/\\][^\s"'<>]+|/(?:[\w.-]+/)*[\w.-]+)(?=[\s"'<>),;\]}]|$)"""
)
SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:gh[pousr]_|github_pat_|sk-(?:proj-|svcacct-)?)[\w-]{16,}"
    r"|https?://[^/\s@]+:[^/\s@]+@", re.I
)
IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
IPV6 = re.compile(r"(?:[0-9a-fA-F]{0,4}:){2,}[0-9a-fA-F:.]*")


def _json(path: Path, label: str) -> dict:
    return json_object(path.read_bytes(), label)


def _encoded(payload: dict) -> bytes:
    return (json.dumps(payload, sort_keys=True, ensure_ascii=True, indent=2, allow_nan=False) + "\n").encode()


def _save(path: Path, data: bytes) -> None:
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as staging:
        tmp = Path(staging.name)
        try:
            staging.write(data)
            staging.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _safe_text(text: str, *, lockfile: bool = False) -> None:
    local_values = {socket.gethostname(), socket.getfqdn(), getpass.getuser()}
    for value in local_values - {""}:
        # Match local identifiers as whole words, including path components.
        if re.search(rf"(?<![\w-]){re.escape(value)}(?![\w-])", text, re.I):
            raise HarnessError("bundle contains a local identifier")
    if PRIVATE_FIELD.search(text) or SECRET.search(text) or LOCAL_PATH.search(text):
        raise HarnessError("bundle contains private metadata")
    # Four-part version identifiers in UV package records and wheel filenames
    # are not addresses. URL authorities stay subject to the same IP checks.
    ip_text = text
    if lockfile:
        ip_text = re.sub(r'(?m)^version = "\d+(?:\.\d+){3}"$', "", ip_text)
        ip_text = re.sub(r"(?<=[\w]-)(?:\d{1,3}\.){3}\d{1,3}(?=-[\w.-]+\.whl\b)", "", ip_text)
    if IPV4.search(ip_text):
        raise HarnessError("bundle contains a network address")
    for match in IPV6.finditer(text):
        with contextlib.suppress(ValueError):
            ipaddress.IPv6Address(match[0])
            raise HarnessError("bundle contains a network address")


def _inspect_value(value) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _safe_text(key)
            _inspect_value(item)
    elif isinstance(value, list):
        for item in value:
            _inspect_value(item)
    elif isinstance(value, str):
        _safe_text(value)


def _valid_part(name: str) -> bool:
    return DATASET.fullmatch(name) is not None


def _code_name(name: str) -> bool:
    return name.endswith(".py") or name in ("config.toml", "README.md")


def _env_name(name: str) -> bool:
    return name in ("pyproject.toml", "uv.lock") or re.fullmatch(r"requirements[\w.-]*\.txt", name) is not None


def _relative(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if str(p) != name or not p.parts or not all(_valid_part(part) for part in p.parts):
        raise HarnessError("unsafe bundle path")
    _safe_text(name)
    return p


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _walk(root: Path):
    if root.is_symlink():
        raise HarnessError("bundle paths must not be symbolic links")
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise HarnessError("bundle paths must be regular files or directories")
        if path.is_file():
            yield path


def _checksums(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): _digest(p) for p in _walk(root) if p != root / "manifest.json"}


def _code_hash(checksums: dict) -> str:
    code = {key.removeprefix("code/"): value for key, value in checksums.items() if key.startswith("code/")}
    return hashlib.sha256(_encoded(code)).hexdigest()


def _owned_file(source: Path, root: Path) -> Path:
    if source.is_symlink() or source.resolve() != root.resolve() / source.relative_to(root):
        raise HarnessError("bundle paths must not traverse symbolic links")
    return source


def _copy_declarations(method: str, source: Path, work: Path):
    dest = work / "code/EasyTSAD/Methods" / method
    for directory, subdirs, names in os.walk(source):
        subdirs[:] = sorted(d for d in subdirs if not d.startswith(".") and d not in (
            "__pycache__", "environment", "logs", "paper", "reproduction", "upstream", "weights",
            "checkpoints", "datasets", "results"))
        for name in sorted(names):
            if _code_name(name):
                p = _owned_file(Path(directory) / name, source)
                target = dest / p.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
    if not (dest / f"{method}.py").is_file():
        raise HarnessError("method adapter is missing")

    project = source / "environment"
    registry = ROOT / "envs/registry.toml"
    if not (project / "pyproject.toml").is_file() and registry.is_file():
        for env, entry in tomllib.loads(registry.read_text())["envs"].items():
            if method in entry.get("methods", []):
                relative = _relative(entry.get("project", f"envs/{env}"))
                project = ROOT.joinpath(*relative.parts)
                break
    if project.is_dir():
        for p in sorted(project.iterdir()):
            if p.is_file() and _env_name(p.name):
                _owned_file(p, ROOT if p.is_relative_to(ROOT) else source)
                (work / "env").mkdir(exist_ok=True)
                data = p.read_text()
                if project != source / "environment":
                    # Rebase the shared environment's editable framework reference.
                    prefix = os.path.relpath(ROOT, project)
                    framework = os.path.relpath(ROOT, source / "environment")
                    data = re.sub(
                        r'(\b(?:editable|path)\s*=\s*")' + re.escape(prefix) + r'/?"',
                        lambda match: match[1] + framework + '"', data,
                    )
                _save(work / "env" / p.name, data.encode())


def _score_names(path: Path, *, read=False) -> set[str]:
    with ZipFile(path) as archive:
        names = []
        for member in archive.infolist():
            name = member.filename
            if not name.endswith(".npy") or not _valid_part(name):
                raise HarnessError("score archive must contain flat NumPy arrays")
            _safe_text(name)
            if member.extra or member.comment or member.file_size > MAX_MEMBER:
                raise HarnessError("unsupported score archive member")
            names.append(name[:-4])
            if read:
                with archive.open(member) as stream:
                    _numeric_npy(stream, member.file_size)
        if archive.comment or not names or len(names) != len(set(names)):
            raise HarnessError("invalid score archive")
        if sum(m.file_size for m in archive.infolist()) > MAX_TOTAL:
            raise HarnessError("score archive exceeds size limit")
        return set(names)


def _numeric_npy(stream, size: int) -> None:
    import ast
    import math
    import struct
    prefix = stream.read(8)
    if prefix[:6] != b"\x93NUMPY" or prefix[6:] not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise HarnessError("invalid NumPy score array")
    count_format = "<H" if prefix[6] == 1 else "<I"
    length_bytes = stream.read(struct.calcsize(count_format))
    if len(length_bytes) != struct.calcsize(count_format):
        raise HarnessError("invalid NumPy score header")
    length, = struct.unpack(count_format, length_bytes)
    if length > 4096:
        raise HarnessError("invalid NumPy score header")
    header = stream.read(length).decode("ascii").strip()
    try:
        parsed = ast.literal_eval(header)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        raise HarnessError("invalid NumPy score header") from None
    if not isinstance(parsed, dict) or parsed.keys() != {"descr", "fortran_order", "shape"}:
        raise HarnessError("invalid NumPy score header")
    dtype = re.fullmatch(r"[<>|=][fiub]([1248])", str(parsed["descr"]))
    shape = parsed["shape"]
    if (not dtype or type(parsed["fortran_order"]) is not bool or not isinstance(shape, tuple)
            or not shape or not all(type(x) is int and x > 0 for x in shape)
            or stream.tell() + math.prod(shape) * int(dtype[1]) != size):
        raise HarnessError("score arrays must contain only numeric data")


def _pack_scores(out, run: Path, selected: set[str], score_dir: Path):
    archive = run / "scores.npz"
    with contextlib.ExitStack() as contexts:
        previous = contexts.enter_context(ZipFile(_owned_file(archive, ROOT))) if archive.is_file() else None
        output = contexts.enter_context(ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=3))
        for curve in sorted(selected):
            leaf = curve + ".npy"
            if not _valid_part(leaf):
                raise HarnessError("invalid curve name")
            _safe_text(leaf)
            path = score_dir / leaf
            if path.is_file():
                src = contexts.enter_context(_owned_file(path, ROOT).open("rb"))
            elif previous is not None and leaf in previous.namelist():
                src = contexts.enter_context(previous.open(leaf))
            else:
                raise HarnessError("completed dataset is missing retained scores")
            with src, output.open(leaf, "w") as dst:
                shutil.copyfileobj(src, dst)
    _score_names(out, read=True)


def _finished_runs(method: str, source: Path, all_done: bool):
    roots = (source / "reproduction/runs", ROOT / "LiveLeaderBoard/results/runs" / method)
    best = {}
    for base in roots:
        for path in sorted(base.glob("*/*/*/manifest.json")):
            data = _json(_owned_file(path, ROOT), "benchmark manifest")
            if data.get("method") != method or data.get("status") != "success" or data.get("partial"):
                continue
            dataset, schema = data.get("dataset"), data.get("schema")
            if not isinstance(dataset, str) or not _valid_part(dataset) or not isinstance(schema, str) or not _valid_part(schema):
                raise HarnessError("benchmark has an invalid dataset or schema")
            cfg = data.get("config") or {}
            if cfg.get("curves"):
                continue
            finished = data.get("finished_at") or ""
            # One score file per dataset. Prefer the latest complete run across schemas.
            if dataset not in best or finished > best[dataset][0]:
                best[dataset] = (finished, path.parent, data)
    if not all_done and best:
        latest = max(best.values(), key=lambda row: row[0])[2]
        best = {ds: row for ds, row in best.items() if row[2]["schema"] == latest["schema"]}
    return best


def _export_scores(work: Path, method: str, source: Path, all_done: bool) -> list[str]:
    rows = {}
    scores = work / "scores"
    scores.mkdir()
    for dataset, (_, directory, manifest) in _finished_runs(method, source, all_done).items():
        schema = manifest["schema"]
        if manifest.get("result_format") == "easytsad-v1":
            canonical = Path("Results/Evals") / method / schema / dataset
            if not manifest.get("canonical_metrics_committed"):
                continue
            expected = manifest.get("result_sha256") or {}
            if any(manifest.get(field) != (canonical / filename).as_posix()
                   or _digest(_owned_file(ROOT / canonical / filename, ROOT)) !=
                   expected.get(field, expected.get((canonical / filename).as_posix()))
                   for field, filename in (("all_path", "all.json"), ("avg_path", "avg.json"))):
                raise HarnessError("retained native metrics no longer match the completed run")
            metrics = {
                "summary": _json(ROOT / canonical / "avg.json", "native summary"),
                "per_curve": _json(ROOT / canonical / "all.json", "native per-curve metrics"),
                "skipped_all_normal": manifest.get("skipped_all_normal", []),
            }
            score_dir = ROOT / "Results/Scores" / method / schema / dataset
        else:
            original = _json(_owned_file(directory / "metrics.json", ROOT), "legacy metrics")
            metrics = {key: original[key] for key in ("summary", "per_curve", "skipped_all_normal") if key in original}
            score_dir = directory / "scores"
        names = set(metrics.get("per_curve", {})) | set(metrics.get("skipped_all_normal", []))
        _pack_scores(scores / f"scores_{dataset}.npz", directory, names, score_dir)
        rows[dataset] = {"schema": schema, "dataset_type": manifest.get("dataset_type", "UTS"), "metrics": metrics}
    _save(scores / "metrics.json", _encoded(rows))
    return sorted(rows)


def _validate(root: Path) -> tuple[dict, dict]:
    manifest = _json(root / "manifest.json", "bundle manifest")
    method = manifest.get("method")
    fields = {"schema_version", "method", "git_sha", "code_hash", "checksums", "completed_datasets", "exported_at"}
    if (set(manifest) != fields or type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != SCHEMA_VERSION or not isinstance(method, str)
            or not ID_RE.fullmatch(method) or not REVISION.fullmatch(manifest["git_sha"])):
        raise HarnessError("invalid bundle manifest")
    stamp = datetime.fromisoformat(manifest["exported_at"])
    if stamp.tzinfo is None:
        raise HarnessError("bundle timestamp must specify a timezone")
    _inspect_value(manifest)
    checksums = manifest["checksums"]
    paths = {}
    total = 0
    for path in _walk(root):
        name = path.relative_to(root).as_posix()
        parts = _relative(name).parts
        size = path.stat().st_size
        total += size
        if size > MAX_MEMBER or total > MAX_TOTAL:
            raise HarnessError("bundle exceeds size limit")
        if name == "manifest.json":
            continue
        if parts[0] == "code" and len(parts) > 4 and parts[:4] == ("code", "EasyTSAD", "Methods", method) and _code_name(parts[-1]):
            pass
        elif parts[0] == "env" and len(parts) == 2 and _env_name(parts[-1]):
            pass
        elif name in ("scores/metrics.json", "provenance/summary.json"):
            pass
        elif len(parts) == 2 and parts[0] == "scores" and parts[1].startswith("scores_") and path.suffix == ".npz":
            pass
        else:
            raise HarnessError("bundle has a file outside its declared layout")
        paths[name] = path
        if path.suffix != ".npz":
            if size > MAX_TEXT:
                raise HarnessError("source or metadata exceeds size limit")
            _safe_text(path.read_text(), lockfile=name == "env/uv.lock")
    if checksums.keys() != paths.keys() or any(not DIGEST.fullmatch(value) or _digest(paths[key]) != value
                                                for key, value in checksums.items()):
        raise HarnessError("bundle checksum mismatch")
    if manifest["code_hash"] != _code_hash(checksums) or f"code/EasyTSAD/Methods/{method}/{method}.py" not in paths:
        raise HarnessError("bundle code hash mismatch or missing adapter")
    for key in ("scores/metrics.json", "provenance/summary.json"):
        if key not in paths:
            raise HarnessError("bundle metadata is missing")
    provenance = _json(paths["provenance/summary.json"], "bundle provenance")
    if set(provenance) - {"cuda_version", "python_version"} or not all(VERSION.fullmatch(value) for value in provenance.values()):
        raise HarnessError("unsupported bundle provenance")
    metrics = _json(paths["scores/metrics.json"], "bundle metrics")
    _inspect_value(metrics)
    if (manifest["completed_datasets"] != sorted(metrics)
            or {p for p in paths if p.endswith(".npz")} != {f"scores/scores_{ds}.npz" for ds in metrics}):
        raise HarnessError("completed datasets disagree with retained scores")
    for dataset, row in metrics.items():
        if (not _valid_part(dataset) or not isinstance(row, dict) or set(row) != {"schema", "dataset_type", "metrics"}
                or not _valid_part(row["schema"]) or row["dataset_type"] not in {"UTS", "MTS"}):
            raise HarnessError("invalid retained benchmark metadata")
        metrics_row = row["metrics"]
        if set(metrics_row) - {"summary", "per_curve", "skipped_all_normal"}:
            raise HarnessError("unsupported benchmark metrics")
        names = set(metrics_row.get("per_curve", {})) | set(metrics_row.get("skipped_all_normal", []))
        if _score_names(paths[f"scores/scores_{dataset}.npz"], read=True) != names:
            raise HarnessError("retained curve names disagree with metrics")
    return manifest, metrics


def _archive_type(path: Path) -> str:
    if path.name.endswith((".tar.gz", ".tgz")):
        return "gzip"
    if path.name.endswith(".tar.zst"):
        return "zstd"
    raise HarnessError("archive must end in .tar.gz or .tar.zst")


def _zstd(source, output, *, decode=False):
    executable = shutil.which("zstd")
    if executable is None:
        raise HarnessError("install zstd to use .tar.zst bundles")
    command = [executable, "--quiet", "--stdout"]
    if decode:
        command.append("--decompress")
    with subprocess.Popen(command, stdin=source, stdout=subprocess.PIPE if decode else output,
                          stderr=subprocess.DEVNULL) as process:
        if decode:
            total = 0
            with process.stdout as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    total += len(chunk)
                    if total > MAX_TOTAL + (64 << 20):
                        process.kill()
                        raise HarnessError("bundle exceeds decompressed size limit")
                    output.write(chunk)
        if process.wait():
            raise HarnessError("cannot process zstd bundle")


def _write_archive(root: Path, out: Path, work: Path):
    archive_type = _archive_type(out)
    plain = work / "archive.tar"
    with tarfile.open(plain, "w", format=tarfile.PAX_FORMAT) as archive:
        for path in _walk(root):
            info = tarfile.TarInfo(path.relative_to(root).as_posix())
            info.size = path.stat().st_size
            with path.open("rb") as source:
                archive.addfile(info, source)
    candidate = work / "compressed"
    with plain.open("rb") as source, candidate.open("wb") as stream:
        if archive_type == "gzip":
            with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed:
                shutil.copyfileobj(source, compressed)
        else:
            _zstd(source, stream)
    os.rename(candidate, out)


def _extract(source: Path, work: Path) -> Path:
    if source.is_dir() and not source.is_symlink():
        return source
    root = work / "bundle"
    root.mkdir()
    archive_type = _archive_type(source)
    if archive_type == "zstd":
        plain = work / "archive.tar"
        with source.open("rb") as stream, plain.open("wb") as out:
            _zstd(stream, out, decode=True)
        source = plain
    seen = set()
    size = 0
    with tarfile.open(source, "r:gz" if archive_type == "gzip" else "r:") as archive:
        for member in archive:
            rel = _relative(member.name)
            size += member.size
            if (not member.isfile() or rel in seen or member.size > MAX_MEMBER or size > MAX_TOTAL
                    or member.uname or member.gname or set(member.pax_headers) - {"path", "size"}):
                raise HarnessError("unsupported bundle archive entry")
            seen.add(rel)
            target = root.joinpath(*rel.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as stream, target.open("xb") as out:
                shutil.copyfileobj(stream, out)
    return root


@contextlib.contextmanager
def _bundle_errors():
    try:
        yield
    except (OSError, AuditError, BadZipFile, tarfile.TarError, TypeError, ValueError, KeyError, AttributeError) as error:
        raise HarnessError(f"cannot process bundle ({type(error).__name__})") from None


def export_bundle(method: str, out: Path, *, all_done: bool = False, archive: bool = False) -> Path:
    if not ID_RE.fullmatch(method):
        raise HarnessError("invalid method name")
    source = load().methods_dir / method
    if not source.is_dir() or source.is_symlink():
        raise HarnessError("method source is missing")
    if out.exists() or out.is_symlink():
        raise HarnessError("bundle output already exists")
    with _bundle_errors():
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".bundle-") as staging:
            work = Path(staging)
            root = work / "bundle"
            _copy_declarations(method, source, root)
            datasets = _export_scores(root, method, source, all_done)
            import platform
            versions = {"python_version": platform.python_version(), "cuda_version": os.environ.get("CUDA_VERSION", "")}
            _save(root / "provenance/summary.json", _encoded({key: value for key, value in versions.items()
                                                           if VERSION.fullmatch(value)}))
            checksums = _checksums(root)
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
            _save(root / "manifest.json", _encoded({
                "schema_version": SCHEMA_VERSION, "method": method, "git_sha": revision.stdout.strip(),
                "code_hash": _code_hash(checksums), "completed_datasets": datasets,
                "exported_at": now(), "checksums": checksums,
            }))
            _validate(root)
            if archive or out.name.endswith((".tar.gz", ".tar.zst", ".tgz")):
                _write_archive(root, out, work)
            else:
                os.rename(root, out)
    return out


def _registry(method: str, local: Path, bundle_env: Path) -> bytes | None:
    import tomlkit
    registry = ROOT / "envs/registry.toml"
    doc = tomlkit.parse(registry.read_text()) if registry.is_file() else tomlkit.document()
    envs = doc.setdefault("envs", tomlkit.table(is_super_table=True))
    name = f"method_{method}"
    if not (bundle_env / "pyproject.toml").is_file():
        if any(method in spec.get("methods", []) for spec in envs.values()):
            return None
        if "torch2" not in envs:
            return None
        envs["torch2"]["methods"].append(method)
    else:
        require = tomllib.loads((bundle_env / "pyproject.toml").read_text()).get("project", {}).get("requires-python")
        if not isinstance(require, str) or not require.strip():
            raise HarnessError("bundle environment must declare project.requires-python")
        _safe_text(require)
        for key, spec in envs.items():
            if key != name and method in spec.get("methods", []):
                spec["methods"] = [item for item in spec["methods"] if item != method]
        envs[name] = {"project": (local / "environment").relative_to(ROOT).as_posix(),
                      "python": require, "description": "Imported method environment", "methods": [method]}
    return tomlkit.dumps(doc).encode()


def _result_files(location: Path, root: Path, manifest: dict, metrics: dict, digest: str, *, verify: bool):
    status = {}
    for dataset, row in metrics.items():
        run_id = f"bundle-{digest[:16]}"
        suffix = Path(manifest["method"], row["schema"], dataset, run_id)
        here = location / suffix
        here.mkdir(parents=True)
        shutil.copyfile(root / "scores" / f"scores_{dataset}.npz", here / "scores.npz")
        _save(here / "metrics.json", _encoded(row["metrics"]))
        _save(here / "manifest.json", _encoded({
            "run_id": run_id, "method": manifest["method"], "schema": row["schema"], "dataset": dataset,
            "dataset_type": row["dataset_type"], "status": "success", "finished_at": manifest["exported_at"],
            "imported": True, "origin": "bundle_import",
        }))
        if verify:
            report = audit(here)
            status[dataset] = report["integrity_status"]
            if status[dataset] != "passed":
                raise HarnessError("Verify found incomplete or invalid benchmark metrics")
    return status


def _conflict(method: str, dest: Path, task_dir: Path, digest: str, stamp: float, policy: str) -> str:
    state = task_dir / "state.json"
    if state.is_file() and _json(state, "local task state").get("bundle_hash") == digest:
        return "unchanged"
    existing = [p for p in (state, dest / f"{method}.py", dest / "config.toml", dest / "environment/pyproject.toml") if p.is_file()]
    if not existing or policy == "replace":
        return "import"
    if policy == "keep-local" or max(p.stat().st_mtime for p in existing) >= stamp:
        return "kept_local"
    return "import"


def _install(src: Path, dest: Path) -> None:
    for path in _walk(src):
        target = dest / path.relative_to(src)
        _owned_file(target, ROOT)
        if target.is_file() and _digest(target) == _digest(path):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as staging:
            temp_path = Path(staging.name)
            try:
                with path.open("rb") as stream:
                    shutil.copyfileobj(stream, staging)
                staging.close()
                os.replace(temp_path, target)
            finally:
                temp_path.unlink(missing_ok=True)


@contextlib.contextmanager
def _import_lease(cfg, method):
    configured = cfg.raw.get("interactive", {}).get("runtime_dir", "runtime/harness-workbench")
    runtime = Path(os.environ.get("TSAD_HARNESS_RUNTIME", configured)).expanduser()
    store = Store(ROOT / runtime / "state.sqlite3")
    owner = identity("bundle")
    try:
        jobs = [job for job in store.all("jobs") if job.get("method") == method]
        if any(job["status"] in {"running", "queued", "waiting_gpu"} for job in jobs):
            raise HarnessError("pause the active method job before importing")
        if not store.acquire(["method:" + method], owner, mode="write"):
            raise HarnessError("method has an active harness lease")
        yield store, jobs
    finally:
        store.release(owner)
        store.close()


def import_bundle(bundle_path: Path, *, conflict: str = "keep-newer", dry_run: bool = False, verify: bool = False) -> dict:
    if conflict not in {"keep-newer", "keep-local", "replace"}:
        raise HarnessError("unknown bundle conflict policy")
    with _bundle_errors(), runtime_scratch("bundle") as tmp:
        work = Path(tmp)
        root = _extract(bundle_path, work)
        manifest, metrics = _validate(root)
        method = manifest["method"]
        digest = hashlib.sha256(_encoded({"method": method, "checksums": manifest["checksums"]})).hexdigest()
        cfg = load()
        dest = cfg.methods_dir / method
        task_dir = cfg.tasks_dir / method
        runs = ROOT / "LiveLeaderBoard/results/runs"
        stage = work / "runs"
        verification = _result_files(stage, root, manifest, metrics, digest, verify=verify)
        stamp = datetime.fromisoformat(manifest["exported_at"]).timestamp()
        selection = _conflict(method, dest, task_dir, digest, stamp, conflict)
        result = {"method": method, "dry_run": dry_run, "action": selection,
                  "completed_datasets": manifest["completed_datasets"], "verification": verification}
        if dry_run or selection != "import":
            return result
        lock = ROOT / "envs/registry.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with _import_lease(cfg, method) as (store, jobs), lock.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            # Recheck after acquiring the lock shared with registry writers.
            result["action"] = _conflict(method, dest, task_dir, digest, stamp, conflict)
            if result["action"] != "import":
                return result
            registry = _registry(method, dest, root / "env")
            _owned_file(task_dir / "state.json", ROOT)
            _owned_file(task_dir / "task.toml", ROOT)
            task_dir.mkdir(parents=True, exist_ok=True)
            spec = {"method": method, "created_at": manifest["exported_at"]}
            task = Task(task_dir, spec, {
                "phase": "DONE", "status": "done", "imported": True, "origin": "bundle_import",
                "bundle_hash": digest, "completed_datasets": manifest["completed_datasets"],
                "history": [], "counters": {}, "session_id": None,
            })
            with task.lock():
                _install(root / "code/EasyTSAD/Methods" / method, dest)
                _install(root / "env", dest / "environment")
                _install(stage, runs)
                if registry is not None:
                    _save(ROOT / "envs/registry.toml", registry)
                _save(task_dir / "task.toml", _dump_toml(spec).encode())
                task.save()
                job_id = next((job["id"] for job in jobs if job.get("taskId") == method), method)
                store.put("jobs", {
                    "id": job_id, "method": method, "taskId": method, "stage": "DONE", "status": "done",
                    "imported": True, "origin": "bundle_import", "completedDatasets": manifest["completed_datasets"],
                    "createdAt": manifest["exported_at"], "datasetResults": {}, "diagnostics": [], "repairRounds": 0,
                })
        return {**result, "status": "done", "imported": True}
