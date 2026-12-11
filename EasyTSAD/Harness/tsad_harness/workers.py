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

from .config import ROOT, HarnessError
from .diagnostic import DiagnosticPacket, packet_from_findings
from .skill_loader import load_skill


class WorkerHandoffError(HarnessError):
    pass


ROLE_SKILLS = {'fetcher': 'fetch', 'hyperparameters': 'research-hyperparameters', 'interface': 'research-interface', 'environment': 'research-environment', 'implementer': 'implement', 'diagnoser': 'diagnose-code'}

def role_prompt(role: str) -> str:
    return load_skill(ROLE_SKILLS[role] + "/SKILL.md").strip()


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
        return [paths["diagnosis"], task.method_dir / "reproduction/official_probe.py"]
    if role == "implementer":
        return [task.method_dir / name for name in
                (f"{task.method}.py", "__init__.py", "config.toml", "reproduction/official_probe.py")]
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
    guidance = ""
    context = dict(context or {})
    if role == "diagnoser":
        supplied = context.get("diagnostic_packet")
        packet = (DiagnosticPacket(**supplied) if isinstance(supplied, dict) else supplied)
        if packet is None:
            findings = context.get("findings") or context.get("implementation_errors") or []
            packet = packet_from_findings(findings, [relative(p) for p in write_paths(task, role)])
        context["diagnostic_packet"] = packet.as_dict()
    source = layout(task)["source"]
    if role != "fetcher" and source.is_file():
        with contextlib.suppress(HarnessError, OSError, ValueError):
            if library_source(parse_artifact(source, source.read_text(), "source")):
                guidance += (load_skill("fragments/worker-6.md"))
    if role in ("hyperparameters", "interface", "environment"):
        guidance += (
            load_skill("fragments/worker-0.md"))
        if role == "hyperparameters":
            guidance += (
                load_skill("fragments/worker-3.md"))
        elif role == "interface":
            guidance += (
                load_skill("fragments/worker-7.md"))
        else:
            guidance += (
                load_skill("fragments/worker-8.md"))
    if role == "implementer":
        guidance += (
            load_skill("fragments/worker-1.md"))
    if role == "diagnoser":
        guidance += load_skill(packet.skill + "/SKILL.md") + "\n"
        guidance += load_skill("fragments/worker-2.md")
    compatibility = ""
    if role in ("fetcher", "interface"):
        requirement = ("The interface artifact must include a compatibility object: " if role == "interface"
                       else "The discovery artifact may include a compatibility object: ")
        compatibility = (
            requirement
            + load_skill("fragments/worker-4.md"))
    return (guidance + f"You are the TSAD {role} worker. {role_prompt(role) if role != 'diagnoser' else ''}\n" + compatibility
            + load_skill("fragments/worker-5.md")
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
