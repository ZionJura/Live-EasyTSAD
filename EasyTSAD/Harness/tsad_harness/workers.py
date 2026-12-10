"""Artifact contracts for the short lived published DSH CLI workers.

The controller owns phase changes and execution. Workers share the artifact
and method-local write permissions defined here with the MCP server.
"""
from __future__ import annotations

import contextlib
import json
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .config import HARNESS_DIR, ROOT, HarnessError


class WorkerHandoffError(HarnessError):
    pass


ROLES = {
    "fetcher": ("Select an official implementation for a paper-specific method, or a documented library estimator "
                "for an established classical algorithm such as KMeans. For a library record source_type=library, "
                "library={name,import_path,docs_url}, supported=true and evidence that the public API implements "
                "the requested algorithm. Explain the windowing and scoring rule when a generic estimator needs "
                "a time-series wrapper. For a paper repository record repository_url, supported, evidence and "
                "paper={title,url,pdf_url,arxiv_id} when found. If neither implementation is suitable, set "
                "supported=false and explain why in compatibility.reason."),
    "hyperparameters": (
        "Read the paper and official source. Check launch scripts and dataset-specific presets as well as parser defaults. "
        "Put official benchmark overrides in the corresponding [Model_Params.<dataset>] sections in config.toml and use "
        "[Model_Params.Default] for the general settings. In reproduction/hyperparameters.json record the settings, "
        "their source file/line or paper section, and uncertainty. Never tune against benchmark test labels or scores."
    ),
    "interface": "Read the official source and EasyTSAD BaseMethod/TSData contract. Specify input shape, preprocessing, train/test entrypoints, score direction, output shape, timestamps and alignment, with source evidence. Fill compatibility.dataset_types and compatibility.schemas with the actual supported data types and training schemas from official code. Do not force single-channel inputs or UTS/naive when the method supports MTS or other schemas. The method score must be timepoint anomaly scores; document any window/channel aggregation and temporal alignment needed. The controller selects the evaluation plan separately. Do not change the algorithm.",
    "environment": (
        "Read official dependency and import files. Write a dedicated uv project pyproject.toml with Python requirements "
        "and the dependencies needed by the official implementation and EasyTSAD. Check runtime imports of pinned legacy "
        "dependencies. For example, when older Lightning imports pkg_resources, declare a setuptools version below 82. "
        "Record dependency evidence. The controller installs the project; do not run pip or uv."
    ),
    "implementer": "Implement the EasyTSAD adapter from the official upstream code and all three research artifacts. When context has legacy_integration=true, reuse the existing flat source at context.source (the method directory), adapter, config and registered environment named by context.environment_name (such as autotsad), repair only the supplied exception, and do not redownload, research or reconstruct missing research artifacts merely to satisfy the new layout. For a supplied repair handoff, use its resolved evidence, inspect the failing file and necessary callees, publish the minimal method-local repair, then stop. Do not inspect Harness internals or repeat resolved searches to infer extra acceptance requirements. Deliver the method-named Python module, __init__.py and config.toml; existing unchanged deliverables already satisfy this requirement. Perform any necessary score alignment in the adapter; a separate align.py is optional and has no prescribed framework API. Preserve the official algorithm and training defaults. You may create or repair necessary files anywhere within your own method directory, including upstream compatibility fixes and the method-local environment. No source fidelity or hash gate is required. Never change shared evaluators, metrics, thresholds, labels, shared environments or any other directory. Do not install environments or launch experiments; the controller handles execution.",
    "diagnoser": "Diagnose only the supplied actual exception or abnormal score evidence. The deliverable is one executable repair handoff: identify the failing call, its cause and the method-local file to repair, then publish the diagnosis immediately. Do not audit scientific fidelity, investigate unrelated historical runs or repeat resolved source searches. Write category, action, message and evidence to reproduction/diagnosis.json, then stop. Evidence is a list of objects with file (repository-relative path) and line (one-based integer) or error (exact exception text), not citation strings. Request action=repair only for category execution/environment/interface/dimension/alignment/preprocessing/oom backed by that evidence. Low scores, scientific concerns and leakage concerns alone use action=report_only. Never tune on test performance or edit implementation files.",
}


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise HarnessError(f"Artifact path is outside the repository: {path}") from error


def layout(task) -> dict[str, Path]:
    method = task.method_dir
    return {"source": method / "reproduction/source.json",
            "hyperparameters": method / "reproduction/hyperparameters.json",
            "interface": method / "reproduction/adapter.yaml",
            "environment": method / "environment/pyproject.toml",
            "environment_evidence": method / "reproduction/environment.json",
            "diagnosis": method / "reproduction/diagnosis.json"}


def write_paths(task, role: str) -> list[Path]:
    paths = layout(task)
    if role == "fetcher":
        return [paths["source"]]
    if role == "hyperparameters":
        return [paths["hyperparameters"], task.method_dir / "config.toml"]
    if role == "interface":
        return [paths["interface"]]
    if role == "environment":
        return [paths["environment"], paths["environment_evidence"]]
    if role == "diagnoser":
        return [paths["diagnosis"]]
    if role == "implementer":
        return [task.method_dir / name for name in
                (f"{task.method}.py", "__init__.py", "config.toml")]
    raise HarnessError("Unknown CLI worker role " + role)


def is_write_allowed(task, role: str, path: Path) -> bool:
    """Check both the lexical assignment and its resolved destination."""
    candidate = Path(path)
    if ".." in candidate.parts:
        return False
    root = ROOT.resolve()
    candidate = candidate if candidate.is_absolute() else root / candidate
    resolved = candidate.resolve()
    if not candidate.is_relative_to(root) or not resolved.is_relative_to(root):
        return False
    for checked in (candidate, resolved):
        if any(part.startswith(".") or part in ("venv", "node_modules", "__pycache__", "access-token")
               for part in checked.relative_to(root).parts):
            return False
    assigned = {item.absolute() for item in write_paths(task, role)}
    if role == "implementer":
        method = task.method_dir.absolute()
        return (method.resolve() == method and candidate != method and resolved != method
                and candidate.is_relative_to(method) and resolved.is_relative_to(method))
    return candidate in assigned and resolved == candidate


def prompt(task, role: str, context: dict | None = None) -> str:
    skill_name = {"fetcher": "fetch-repository", "hyperparameters": "research-hyperparameters",
                  "interface": "research-interface", "environment": "research-environment"}.get(role)
    guidance = ""
    if skill_name:
        skill = HARNESS_DIR / "dsh-host/skills" / skill_name / "SKILL.md"
        # The separately installed host can supply additional guidance. The
        # role instructions below also work in a clean Python-only checkout.
        with contextlib.suppress(FileNotFoundError):
            guidance = f"Domain skill (EasyTSAD/Harness/dsh-host/skills/{skill_name}/SKILL.md):\n{skill.read_text()}\n\n"
    source = layout(task)["source"]
    if role != "fetcher" and source.is_file():
        with contextlib.suppress(HarnessError, OSError, ValueError):
            if library_source(parse_artifact(source, source.read_text(), "source")):
                guidance += ("The selected implementation is the documented library in reproduction/source.json. "
                             "Use its public API and the recorded time-series scoring approach as the upstream source. "
                             "Record library defaults and benchmark settings with their evidence, and declare the "
                             "package in the method's environment when writing dependencies.\n")
    if role in ("hyperparameters", "interface", "environment"):
        guidance += (
            "Research only your assigned deliverable. The output contract is supplied here; do not "
            "search Harness internals, validation code, other workers' outputs or other methods to infer "
            "additional requirements. Read the assigned official entrypoint and its necessary callees; "
            "the interface worker may also read BaseMethod and TSData. Once the effective behavior and "
            "source evidence are established, publish your assigned files and stop. Record unresolved "
            "details in your artifact rather than expanding the investigation. The controller owns "
            "installation, evaluation planning and execution; IMPLEMENT owns executable adaptation.\n")
        if role == "hyperparameters":
            guidance += (
                "config.toml uses [Model_Params.Default] for official parameter values; optional "
                "[Data_Params] declares preprocessing only when required by the official method. "
                "hyperparameters.json records parameter values, origins and uncertainty; provenance "
                "may be nested with each parameter and has no fixed layout. Do not copy another method's "
                "values or add dataset-specific tuning.\n")
        elif role == "interface":
            guidance += (
                "adapter.yaml is a mapping with nonempty source, target and align sections "
                "and the compatibility object described below. Provenance may accompany the relevant "
                "entries. The sections may be descriptive mappings "
                "or text; no undocumented callable, adapter base class or additional format is required.\n")
        else:
            guidance += (
                "environment/pyproject.toml must declare [project] name, requires-python and dependencies. "
                "reproduction/environment.json is a nonempty object recording dependency evidence and "
                "compatibility adjustments; there is no additional fixed schema. Select dependencies "
                "from the official execution imports, including the EasyTSAD runtime requirements; "
                "do not inspect installer or validator internals.\n")
    if role == "implementer":
        guidance += (
            "Attach EasyTSAD.Runtime.Progress.progress_iter or report_progress to real completed batches, "
            "iterations and other available units. Give the total when known and the epoch when counts reset. "
            "Name the boundaries of any fitting or scoring call without a progress callback.\n")
    if role == "diagnoser":
        guidance += (
            "For progress_stalled or progress_anomaly, use the observed stage, counters and resource sample "
            "to inspect the exact call or callback. Distinguish missing instrumentation from blocked computation; "
            "repair an evidenced cause without simulating progress or tuning the method.\n")
    compatibility = ""
    if role in ("fetcher", "interface"):
        requirement = ("The interface artifact must include a compatibility object: " if role == "interface"
                       else "The discovery artifact may include a compatibility object: ")
        compatibility = (
            requirement
            + "task_type=nonempty string describing the actual task, supported=true|false, "
            "dataset_types=[UTS and/or MTS], schemas=[naive, mts, all_in_one, zero_shot, "
            "zero_shot_cross_ds as supported], reason=string. When supported=true, task_type must be "
            "'time_series_anomaly_detection'. When supported=false, record the actual task type "
            "(e.g. 'time_series_classification') and explain the incompatibility in reason. Use empty lists when unsupported "
            "or not yet established during discovery. State evidence and uncertainty; "
            "compatibility describes capabilities, not a selected evaluation plan. For a verified MTS adapter, "
            "set compatibility.mts_input_layout=time_channels and document how the model infers the channel count, "
            "keeps channels together, and aligns one finite score with each test timestamp, including incomplete "
            "windows. Document validation on the training split and exclude test labels from fitting/scoring. "
            "Place upstream MTS parameters by dataset under evaluation.mts_hparams; do not overwrite UTS defaults. "
            "If a model only scores complete windows, record the boundary policy before opting in. "
            "For the interface, also record "
            "compute_device=cpu|cuda|auto based on the actual execution entrypoint and enabled algorithms, with "
            "source evidence: cpu for a CPU-only implementation, cuda when CUDA is required, auto when both paths "
            "are supported. One CPU-only component does not establish that the whole method is CPU-only. "
            "Describe required_modalities as a list (for example [numeric, text]). If a required modality is absent "
            "from the prepared numeric datasets, set supported=false and explain the missing input.\n")
    return (guidance + f"You are the TSAD {role} worker. {ROLES[role]}\n" + compatibility
            + "Use the scoped tsad worker tools. All file paths and evidence paths must be repository-relative. "
            "Do not launch experiments or mutate any files outside your write_paths or write_roots. "
            "Use read_file/list_files/search_files to inspect source and publish_file to publish artifacts.\n"
            + json.dumps({"method": task.method, "task": relative(task.dir),
                          "method_dir": relative(task.method_dir),
                          "paper_dir": relative(task.method_dir / "paper"),
                          "paper": task.spec.get("paper"), "code_url": task.spec.get("code_url"),
                          "artifacts": {k: relative(v) for k, v in layout(task).items()},
                          "write_paths": [relative(p) for p in write_paths(task, role)],
                          "write_roots": [relative(task.method_dir)] if role == "implementer" else [],
                          "context": context or {}}, ensure_ascii=False, indent=2))


def repair_evidence(evidence) -> bool:
    """Only concrete, inspectable source or execution evidence permits repair."""
    if not isinstance(evidence, list) or not evidence:
        return False
    valid = False
    for item in evidence:
        if not isinstance(item, dict):
            return False
        name = item.get("file") or item.get("path")
        if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
            return False
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file() or path.stat().st_size > 10_000_000:
            return False
        text = path.read_text(errors="replace")
        line = item.get("line")
        location = item.get("location")
        finding = item.get("error") or item.get("finding")
        source_location = (isinstance(line, int) and not isinstance(line, bool) and 1 <= line <= len(text.splitlines()))
        source_location = source_location or (isinstance(location, str) and bool(location.strip()) and location in text)
        actual_error = isinstance(finding, str) and bool(finding.strip()) and finding in text
        if not source_location and not actual_error:
            return False
        valid = True
    return valid


def parse_artifact(path: Path, text: str, role: str) -> dict:
    try:
        data = (tomllib.loads(text) if path.suffix == ".toml" else
                yaml.safe_load(text) if path.suffix == ".yaml" else json.loads(text))
    except (ValueError, yaml.YAMLError) as error:
        raise HarnessError(f"Invalid {role} artifact {path.name}: {error}") from error
    if not isinstance(data, dict) or not data:
        raise HarnessError(f"{role} artifact {path.name} must be a nonempty object")
    return data


def library_source(data: dict) -> dict | None:
    if data.get("source_type") != "library":
        return None
    library = data.get("library")
    if not isinstance(library, dict):
        raise HarnessError("Library source requires name, import_path and docs_url")
    name, symbol, docs = (library.get(key) for key in ("name", "import_path", "docs_url"))
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise HarnessError("Library source requires a Python distribution name")
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", symbol):
        raise HarnessError("Library source requires a qualified import_path")
    url = urlsplit(docs) if isinstance(docs, str) else None
    if not url or url.scheme != "https" or not url.hostname or url.username is not None:
        raise HarnessError("Library source requires an HTTPS documentation URL")
    return library


def validate(task, role: str) -> dict:
    """Require parseable structured handoffs before the dependent phase runs."""
    paths = layout(task)
    if role == "implementer":
        required = write_paths(task, role)
        for path in required:
            if not path.is_file() or not path.read_text().strip():
                raise HarnessError(f"Implementer did not produce {relative(path)}")
        return {"files": [relative(p) for p in required]}
    key = {"fetcher": "source", "diagnoser": "diagnosis"}.get(role, role)
    path = paths[key]
    if not path.is_file():
        raise HarnessError(f"{role} did not produce {relative(path)}")
    data = parse_artifact(path, path.read_text(), role)
    if role in ("fetcher", "interface") and "compatibility" in data:
        compatibility = data["compatibility"]
        if (not isinstance(compatibility, dict)
                or not isinstance(compatibility.get("task_type"), str)
                or not compatibility["task_type"].strip()
                or not isinstance(compatibility.get("supported"), bool)
                or not isinstance(compatibility.get("reason"), str)):
            raise HarnessError("Compatibility requires a nonempty task_type string, supported=true|false and reason string")
        if compatibility["supported"] and compatibility["task_type"] != "time_series_anomaly_detection":
            raise HarnessError("Supported compatibility requires task_type=time_series_anomaly_detection")
        if compatibility.get("compute_device", "auto") not in ("cpu", "cuda", "auto"):
            raise HarnessError("Compatibility compute_device must be cpu, cuda or auto")
        if "mts_input_layout" in compatibility and (
                compatibility["mts_input_layout"] != "time_channels"
                or "MTS" not in (compatibility.get("dataset_types") or [])
                or "mts" not in (compatibility.get("schemas") or [])):
            raise HarnessError("mts_input_layout=time_channels requires the MTS dataset type and mts schema")
        modalities = compatibility.get("required_modalities", [])
        if not isinstance(modalities, list) or any(not isinstance(item, str) or not item.strip() for item in modalities):
            raise HarnessError("Compatibility required_modalities must be a list of input type names")
        for key, choices in (("dataset_types", {"UTS", "MTS"}),
                             ("schemas", {"naive", "mts", "all_in_one", "zero_shot", "zero_shot_cross_ds"})):
            values = compatibility.get(key)
            if not isinstance(values, list) or any(not isinstance(value, str) or value not in choices for value in values):
                raise HarnessError(f"Compatibility {key} must be a list drawn from {sorted(choices)}")
            if role == "interface" and compatibility["supported"] and not values:
                raise HarnessError(f"Supported interface compatibility requires nonempty {key}")
    if role == "fetcher" and (not isinstance(data.get("supported"), bool) or not data.get("evidence")):
        raise HarnessError("Source discovery requires supported=true|false and source evidence")
    if role == "fetcher" and data["supported"] and not library_source(data) and not data.get("repository_url"):
        raise HarnessError("Source discovery requires repository_url, a documented library, or supported=false")
    if role == "environment":
        project = data.get("project") or {}
        if not project.get("name") or not project.get("requires-python") or "dependencies" not in project:
            raise HarnessError("Environment project needs name, requires-python and dependencies")
        evidence = paths["environment_evidence"]
        if not evidence.is_file() or not isinstance(json.loads(evidence.read_text()), dict) or not json.loads(evidence.read_text()):
            raise HarnessError("Environment research requires reproduction/environment.json evidence")
    if role == "interface" and (data.get("compatibility") or {}).get("supported") is False:
        return data
    if role == "hyperparameters":
        config = task.method_dir / "config.toml"
        if not config.is_file() or not tomllib.loads(config.read_text()):
            raise HarnessError("Hyperparameter research must produce a nonempty config.toml")
    if role == "interface" and any(not data.get(key) for key in ("source", "target", "align")):
        raise HarnessError("Interface research requires source, target and align sections")
    if role == "diagnoser":
        if data.get("action") not in ("repair", "report_only") or not data.get("category"):
            raise HarnessError("Diagnosis requires category and action=repair|report_only")
        allowed = {"execution", "environment", "oom", "interface", "dimension", "alignment", "preprocessing"}
        if data.get("action") == "repair" and (data["category"] not in allowed or not repair_evidence(data.get("evidence"))):
            data["action"] = "report_only"
    return data
