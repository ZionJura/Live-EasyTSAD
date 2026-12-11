"""Audit retained Verify evidence and apply the formal weighted decision."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

from .verify_artifacts import (
    AuditError, checked_digest, finite_number, incomplete, inside, json_object,
    object_value, read_bytes, read_object, relative_path, score_value, valid_digest,
)

PATH_SCHEMA = "repository_relative_v1"
ROLES = ("official", "method")
STATIC_REPORT = "verify/static_verification.json"
DYNAMIC_REPORT = "verify/behavioral_verification.json"
EMPTY_SCORE = {"score_valid": False, "static": None, "dynamic": None, "total": None}


def _repository_location(value, directory: Path, label: str) -> Path:
    rel = relative_path(value, label)
    # Anchor repository-relative paths at the selected batch. A bundle copied
    # out of its checkout still carries the original tasks/ attempt layout.
    prefix = next((p.parent for p in directory.parents if p.name == "verify_evaluation"), None)
    if prefix is not None:
        try:
            local = rel.relative_to(directory.relative_to(prefix).as_posix())
        except ValueError as exc:
            raise AuditError(f"{label} is outside the selected Verify batch") from exc
    elif rel.parts[:2] == ("verify_evaluation", "runs") and len(rel.parts) > 3:
        local = PurePosixPath(*rel.parts[3:])
    else:
        parts = rel.parts
        if parts.count(directory.name) != 1 or parts.index(directory.name) == len(parts) - 1:
            raise incomplete(f"cannot locate repository-relative {label} from the selected batch")
        local = PurePosixPath(*parts[parts.index(directory.name) + 1:])
    if not local.parts or local.parts[0] != "tasks":
        raise AuditError(f"{label} is outside the batch tasks directory")
    return inside(directory, local)


def _row_location(directory: Path, row: dict) -> tuple[Path, dict]:
    record = row.get("evidence_manifest")
    if not record or not row.get("workspace"):
        raise incomplete("row has no workspace or evidence manifest binding")
    record = object_value(record, "evidence manifest record")
    if record.get("path_schema") != PATH_SCHEMA:
        raise incomplete("unsupported evidence manifest path schema")
    workspace = _repository_location(row["workspace"], directory, "workspace")
    manifest = _repository_location(record.get("path"), directory, "evidence manifest")
    if manifest != workspace / "evidence_manifest.json":
        raise AuditError("evidence manifest does not belong to the recorded workspace")
    if relative_path(record["path"], "evidence manifest").parent != relative_path(row["workspace"], "workspace"):
        raise AuditError("evidence manifest and workspace record different locations")
    return manifest, record


def _verified_bytes(path: Path, expected) -> bytes:
    if not valid_digest(expected):
        raise AuditError(f"invalid SHA-256 for {path}")
    data = read_bytes(path)
    if hashlib.sha256(data).hexdigest() != expected:
        raise AuditError(f"SHA-256 mismatch: {path}")
    return data


class RetainedEvidence:
    """Resolve and verify the evidence manifest and its retained files."""

    def __init__(self, manifest: Path, expected: str):
        self.directory = manifest.parent
        payload = json_object(_verified_bytes(manifest, expected), str(manifest))
        if type(payload.get("schema_version")) is not int or payload["schema_version"] != 2:
            raise incomplete("unsupported evidence manifest version")
        if payload.get("file_base") != "manifest_directory":
            raise AuditError("evidence manifest has an invalid file base")
        self.files = object_value(payload.get("files"), "evidence manifest files")
        if not self.files:
            raise incomplete("evidence manifest has no retained files")
        for name, digest in self.files.items():
            path = inside(self.directory, relative_path(name, "evidence file"))
            if name == "evidence_manifest.json" or path == manifest:
                raise AuditError("evidence manifest lists itself")
            checked_digest(path, digest)

    def document(self, name: str) -> dict:
        if name not in self.files:
            raise incomplete(f"file is not bound by the evidence manifest: {name}")
        path = inside(self.directory, PurePosixPath(name))
        return json_object(_verified_bytes(path, self.files[name]), name)


def _bound_task(evidence: RetainedEvidence, row: dict) -> tuple[dict, dict]:
    # Canonical JSON hash from verify_evaluation/task_binding.py.
    binding = evidence.document("input_binding.json")
    if type(binding.get("schema_version")) is not int or binding["schema_version"] != 2 or binding.get("path_schema") != PATH_SCHEMA:
        raise incomplete("unsupported task input binding schema")
    expected = row.get("input_binding_sha256")
    if expected is None:
        raise incomplete("row has no task input binding SHA-256")
    content = {key: value for key, value in binding.items() if key != "sha256"}
    try:
        raw = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (ValueError, RecursionError) as exc:
        raise AuditError("input binding cannot be encoded as canonical JSON") from exc
    if hashlib.sha256(raw).hexdigest() != binding.get("sha256") or binding.get("sha256") != expected:
        raise AuditError("task input binding SHA-256 mismatch")
    task = object_value(binding.get("task"), "input binding task")
    if task != evidence.document("task.json") or task.get("id") != row["id"]:
        raise AuditError("retained task differs from task input binding or row id")
    inputs = object_value(binding.get("inputs"), "input binding inputs")
    return task, inputs


def _input_digest(inputs: dict, path, label: str) -> str:
    if not isinstance(path, str) or not path or path not in inputs:
        raise incomplete(f"input is not recorded in the task binding: {label}")
    snapshot = object_value(inputs[path], f"{label} snapshot")
    if snapshot.get("path") != path:
        raise AuditError(f"snapshot records another path: {label}")
    if snapshot.get("status") == "missing":
        raise incomplete(f"input was missing at binding time: {label}")
    files = object_value(snapshot.get("files"), f"{label} snapshot files")
    digest = files.get(PurePosixPath(path).name)
    if not valid_digest(digest):
        raise AuditError(f"invalid bound file digest: {label}")
    return digest


def _check_materials(evidence: RetainedEvidence, task: dict, inputs: dict) -> None:
    # Portable subset of tsad-verify-onboard/scripts/check_materials.py:
    # compare the retained probe's declarations with the bound task and inputs.
    probe = evidence.document("probe.json")
    if probe.get("mode") != "paired" or not all(probe.get(role) for role in ROLES):
        raise incomplete("probe has no paired method and official materials")
    for field in ("profile", "repo_path", "method_dir"):
        if field in task and field in probe and task[field] != probe[field]:
            raise AuditError(f"probe {field} differs from bound task")
    for field in ("source_analysis", "config_analysis", "probe_config", "paper_spec", "profile"):
        if field in task:
            _input_digest(inputs, task[field], field)
    for role in ROLES:
        if not task.get(role):
            raise incomplete(f"bound task has no {role} declaration")
        declaration = object_value(task[role], f"task {role}")
        spec = object_value(probe[role], f"probe {role}")
        entry = object_value(spec.get("expected_sources") or {}, f"probe {role} expected sources").get("entry")
        if not entry:
            raise incomplete(f"probe {role} has no bound entry")
        entry = object_value(entry, f"probe {role} entry")
        source = declaration.get("source")
        if not source or source != entry.get("path"):
            raise AuditError(f"probe {role} entry differs from bound task")
        if _input_digest(inputs, source, f"{role} source") != entry.get("sha256"):
            raise AuditError(f"probe {role} source SHA-256 differs from task binding")
        for name, record in spec["expected_sources"].items():
            if name == "entry":
                continue
            record = object_value(record, f"probe {role} source {name}")
            if _input_digest(inputs, record.get("path"), f"{role} source {name}") != record.get("sha256"):
                raise AuditError(f"probe {role} source {name} SHA-256 differs from task binding")
        preflight = evidence.document(f"{role}-result.json")
        accepted = {"constructed", "resolved"} if role == "official" else {"constructed"}
        if preflight.get("status") not in accepted:
            raise incomplete(f"{role} preflight did not resolve the bound source")
        if preflight.get("source") != source or preflight.get("class") != declaration.get("symbol"):
            raise AuditError(f"{role} preflight loaded a different source or class")
        if declaration.get("config"):
            config = _input_digest(inputs, declaration["config"], f"{role} config")
            if preflight.get("config_sha256") != config:
                raise AuditError(f"{role} preflight config SHA-256 differs from task binding")
        command = spec.get("command")
        if not isinstance(command, list) or not command or command[0] != declaration.get("python"):
            raise AuditError(f"probe {role} interpreter differs from bound task")


def _measured(report: dict, stage: str) -> float:
    value = report.get(f"formal_{stage}_score")
    if report.get("score_valid") is not True:
        raise incomplete(f"no comparable {stage} score")
    if not score_value(value):
        raise AuditError(f"invalid measured {stage} score")
    return float(value)


def _formal_scores(evidence: RetainedEvidence, retained: dict) -> dict:
    if retained.get("score_valid") is not True or any(
        retained.get(f"{stage}_source") != "measured" for stage in ("static", "dynamic")
    ):
        raise incomplete("both static and dynamic scores must be measured")
    static_report = evidence.document(STATIC_REPORT)
    dynamic_report = evidence.document(DYNAMIC_REPORT)
    static = _measured(static_report, "static")
    dynamic = _measured(dynamic_report, "dynamic")
    static_summary = object_value(static_report.get("static_summary") or {}, "static score summary")
    if not static_summary.get("comparable_categories"):
        raise incomplete("static report has no comparable categories")
    for role in ROLES:
        side = object_value(dynamic_report.get(f"{role}_run") or {}, f"{role} dynamic execution")
        if side.get("status") != "passed" or (side.get("returncode", 0) != 0):
            raise incomplete(f"dynamic report has no completed {role} execution")
    for check in ("probe_config_validation", "probe_output_validation", "dynamic_input_binding"):
        if object_value(dynamic_report.get(check) or {}, check).get("status") == "failed":
            raise incomplete(f"dynamic evidence check failed: {check}")
    # New paired reports carry execution provenance; legacy retained reports
    # continue to use their existing task-binding verification above.
    mode = dynamic_report.get("execution_mode")
    if mode is not None:
        if mode != "bound_subprocess":
            raise incomplete("dynamic execution is not bound to source files")
        binding = object_value(dynamic_report.get("dynamic_input_binding"), "dynamic input binding")
        for role in ("official", "reproduced"):
            path = binding.get(role + "_source_path")
            if path not in evidence.files or evidence.files[path] != binding.get(role + "_source_sha256"):
                raise AuditError(f"{role} dynamic source SHA-256 does not match manifest")
        raw = json.dumps(binding.get("probe"), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(raw).hexdigest() != binding.get("probe_input_sha256"):
            raise AuditError("dynamic probe input SHA-256 mismatch")
    scoring = object_value(dynamic_report.get("continuous_dynamic_score") or {}, "continuous dynamic score")
    coverage = dynamic_report.get("evidence_coverage", scoring.get("evidence_coverage"))
    basis = scoring.get("basis")
    if (not isinstance(basis, str) or not basis or not finite_number(coverage)
            or not 0 < coverage <= 1):
        raise incomplete("dynamic evidence has no comparison basis or coverage")
    components = object_value(scoring.get("components") or {}, "dynamic components")
    if not any(isinstance(component, dict) and score_value(component.get("score"))
               for component in components.values()):
        raise incomplete("dynamic report has no comparable score component")
    if scoring.get("formal_dynamic_score") != dynamic or scoring.get("score_valid") is not True:
        raise AuditError("continuous dynamic score differs from measured dynamic report")
    if retained.get("dynamic_score_basis") != basis or retained.get("dynamic_evidence_coverage") != coverage:
        raise AuditError("result differs from the retained dynamic basis or coverage")

    # Same rounding and strict threshold as verification/reporting/decision.py.
    total = round(0.4 * static + 0.6 * dynamic, 4)
    passed = total > 80
    status = "passed" if passed else "failed"
    scores = {"static": static, "dynamic": dynamic, "total": total}
    if any(not score_value(retained.get(key)) or retained[key] != value for key, value in scores.items()):
        raise AuditError("recorded scores disagree with retained reports and the weighted total")
    decision = object_value(retained.get("decision"), "retained decision")
    decision_scores = object_value(decision.get("scores"), "retained decision scores")
    if (retained.get("verification_status") != status or decision.get("overall_status") != status
            or decision.get("passed") is not passed or decision.get("operator") != ">"
            or decision.get("threshold") != 80
            or any(not score_value(decision_scores.get(f"{key}_score")) or decision_scores[f"{key}_score"] != value
                   for key, value in scores.items())):
        raise AuditError("recorded decision disagrees with the weighted threshold")
    return {
        **scores, "score_valid": True, "status": status, "passed": passed,
        "dynamic_score_basis": basis, "dynamic_evidence_coverage": coverage,
        "threshold": 80, "operator": ">",
        "issues": [] if passed else ["weighted total did not exceed 80"],
    }


def _audit_row(directory: Path, row: dict) -> dict:
    result = {"id": row["id"], **EMPTY_SCORE}
    try:
        manifest, record = _row_location(directory, row)
        if record.get("sha256") is None:
            raise incomplete("evidence manifest has no SHA-256 binding")
        evidence = RetainedEvidence(manifest, record["sha256"])
        retained = evidence.document("result.json")
        if any(key not in row or row[key] != value for key, value in retained.items()):
            raise AuditError("batch summary differs from the retained result")
        task, inputs = _bound_task(evidence, row)
        if retained.get("score_valid") is not True:
            raise incomplete("both static and dynamic scores must be measured")
        _check_materials(evidence, task, inputs)
        result.update(_formal_scores(evidence, retained))
    except AuditError as exc:
        result.update(status=exc.status, passed=False, issues=[str(exc)])
    return result


def _batch_rows(batch: dict) -> list[dict]:
    if any(type(batch.get(key)) is not int or batch[key] != 2
           for key in ("schema_version", "input_binding_schema")) or batch.get("path_schema") != PATH_SCHEMA:
        if (batch.get("schema_version") is None or
                type(batch.get("schema_version")) is int and batch["schema_version"] == 1 or
                type(batch.get("input_binding_schema")) is int and batch["input_binding_schema"] == 1):
            raise AuditError("legacy Verify batch has no current content binding", status="legacy")
        raise incomplete("unsupported Verify batch or input binding schema")
    if batch.get("manifest_sha256") is None:
        raise incomplete("batch has no task manifest SHA-256")
    if not valid_digest(batch["manifest_sha256"]):
        raise AuditError("invalid batch task manifest SHA-256")
    rows = batch.get("rows")
    if not isinstance(rows, list):
        raise AuditError("Verify batch rows must be a list")
    if not rows:
        raise incomplete("Verify batch has no result rows")
    ids = set()
    for row in rows:
        row = object_value(row, "Verify batch row")
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise AuditError("Verify batch has a missing or duplicate row id")
        ids.add(key)
    return rows


def _task_manifest_status(directory: Path, batch: dict, rows: list[dict]) -> str:
    # The batch format records a digest, but original runs did not copy tasks.json.
    path = directory / "tasks.json"
    if not path.exists():
        return "not_retained"
    path = inside(directory, PurePosixPath(path.name))
    document = json_object(_verified_bytes(path, batch["manifest_sha256"]), str(path))
    tasks = document.get("tasks")
    if not isinstance(tasks, list):
        raise AuditError("bound task manifest has no task list")
    expected_ids = [object_value(task, "manifest task").get("id") for task in tasks]
    row_ids = [row["id"] for row in rows]
    if row_ids != expected_ids[:len(row_ids)]:
        raise AuditError("batch rows disagree with the bound task manifest")
    return "passed" if len(row_ids) == len(expected_ids) else "incomplete"


def audit_formal(path: Path) -> dict:
    document = read_object(path)
    selected_result = path.name == "result.json"
    if selected_result:
        if (document.get("mode") == "reference_only" or document.get("decision") == "not_evaluated"
                or ("score_valid" not in document and document.get("path_schema") != PATH_SCHEMA)):
            raise AuditError("legacy or reference-only result has no paired formal score", status="legacy")
        batch_path = next((parent / "RESULTS.json" for parent in path.parents
                           if (parent / "RESULTS.json").is_file()), None)
        if batch_path is None:
            raise incomplete("retained result has no enclosing RESULTS.json for its evidence binding")
        batch_path = inside(batch_path.parent, PurePosixPath("RESULTS.json"))
        batch = read_object(batch_path)
    else:
        batch_path = path
        batch = document
    rows = _batch_rows(batch)
    manifest_status = _task_manifest_status(batch_path.parent, batch, rows)
    if selected_result:
        linked = []
        for row in rows:
            try:
                manifest, _ = _row_location(batch_path.parent, row)
            except AuditError:
                continue
            if manifest.parent / "result.json" == path:
                linked.append(row)
        if len(linked) != 1:
            raise incomplete("retained result is not uniquely linked from its enclosing RESULTS.json")
        rows = linked
    audited = [_audit_row(batch_path.parent, row) for row in rows]
    statuses = {row["status"] for row in audited}
    issues = []
    if manifest_status == "incomplete" and not selected_result:
        statuses.add("incomplete")
        issues.append("bound task manifest contains tasks with no result row")
    status = "failed" if "failed" in statuses else "incomplete" if "incomplete" in statuses else "passed"
    batch_result = {
        **EMPTY_SCORE, "status": status, "passed": status == "passed",
        "score_valid": all(row["score_valid"] for row in audited),
        "task_manifest_status": manifest_status, "rows": audited, "issues": issues,
    }
    if len(audited) == 1:
        batch_result.update({key: audited[0][key] for key in EMPTY_SCORE})
    return batch_result


def audit_dual_gate(directory: Path, *, allow_injected_callbacks: bool = False) -> dict:
    """Check the local dual-gate bundle and recompute its decision and trace score."""
    from .verify_dynamic import trace_match
    directory = Path(directory)
    manifest = read_object(directory / 'dual_gate_manifest.json')
    if manifest.get('schema_version') != 1:
        raise incomplete('unsupported dual gate manifest')
    files = object_value(manifest.get('files'), 'dual gate files')
    required = {STATIC_REPORT, DYNAMIC_REPORT, 'dual_gate_result.json'}
    if not required <= files.keys():
        raise incomplete('dual gate evidence is missing')
    for name, digest in files.items():
        checked_digest(inside(directory, relative_path(name, 'dual gate evidence')), digest)
    static_report = read_object(directory / STATIC_REPORT)
    dynamic_report = read_object(directory / DYNAMIC_REPORT)
    from .verify_static import verify_static
    spec = object_value(manifest.get('static_inputs'), 'static inputs')
    official = inside(directory, relative_path(spec.get('official'), 'official snapshot'))
    reproduced = inside(directory, relative_path(spec.get('reproduced'), 'reproduced snapshot'))
    config = inside(directory, relative_path(spec['config'], 'config snapshot')) if spec.get('config') else None
    patches = inside(directory, relative_path(spec['infra_patches'], 'patch snapshot')) if spec.get('infra_patches') else None
    for path in list(official.rglob('*.py')) + list(reproduced.rglob('*.py')):
        if path.relative_to(directory).as_posix() not in files:
            raise AuditError('unbound source in snapshot')
    measured = verify_static(official, reproduced, config, patches)
    for key in ('formal_static_score', 'score_valid', 'comparable_categories', 'rubric_tree'):
        if measured[key] != static_report.get(key):
            raise AuditError('static report differs from source snapshots')
    result = read_object(directory / 'dual_gate_result.json')
    static = _measured(static_report, 'static')
    dynamic = _measured(dynamic_report, 'dynamic')
    if set(static_report.get('comparable_categories', [])) != {'model_structure', 'training_flow_and_hyperparameters', 'loss'}:
        raise incomplete('static rubric is incomplete')
    for role in ('official', 'reproduced'):
        if dynamic_report.get(role + '_run', {}).get('status') != 'passed':
            raise incomplete(f'{role} did not complete')
    for check in ('probe_config_validation', 'probe_output_validation', 'dynamic_input_binding'):
        if dynamic_report.get(check, {}).get('status') != 'passed':
            raise incomplete(f'{check} did not pass')
    binding = dynamic_report['dynamic_input_binding']
    raw = json.dumps(binding['probe'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != binding.get('sha256') or digest != binding.get('probe_input_sha256'):
        raise AuditError('probe input binding mismatch')
    mode = dynamic_report.get('execution_mode')
    if mode == 'injected_callback':
        if not allow_injected_callbacks:
            raise incomplete('injected callback execution is only allowed in explicit test mode')
    elif mode == 'bound_subprocess':
        if binding.get('execution_mode') != mode:
            raise AuditError('dynamic execution mode binding mismatch')
        entries = object_value(manifest.get('dynamic_sources'), 'dynamic sources')
        for role in ('official', 'reproduced'):
            entry = entries.get(role)
            rel = relative_path(entry, f'{role} dynamic source')
            if not rel.is_relative_to(relative_path(spec[role], f'{role} static source')):
                raise AuditError(f'{role} dynamic source is outside its static source')
            if binding.get(role + '_source_path') != entry or entry not in files or files[entry] != binding.get(role + '_source_sha256'):
                raise AuditError(f'{role} dynamic source SHA-256 does not match manifest')
        for role, entry in (manifest.get('dynamic_adapters') or {}).items():
            relative_path(entry, f'{role} adapter')
            key = 'adapter_sha256' if role == 'official' else 'reproduced_adapter_sha256'
            if entry not in files or files[entry] != binding.get(key):
                raise AuditError(f'{role} adapter SHA-256 does not match manifest')
    else:
        raise incomplete('dynamic execution mode is not bound')
    traces = dynamic_report['traces']
    match = trace_match(traces['official'], traces['reproduced'], binding['probe']['anomaly_positions'])
    if match != dynamic_report['trace_match'] or dynamic != match['score']:
        raise AuditError('trace match does not match retained trajectories')
    if len(traces['official']) != len(binding['probe']['values']):
        raise AuditError('trace length does not match probe input')
    thresholds = object_value(result.get('thresholds'), 'thresholds')
    total_threshold = thresholds.get('total')
    if not score_value(total_threshold) or any(v is not None and not score_value(v) for v in (thresholds.get('min_static'), thresholds.get('min_dynamic'))):
        raise AuditError('invalid thresholds')
    total = round(.4 * static + .6 * dynamic, 4)
    passed = (total > total_threshold and (thresholds.get('min_static') is None or static >= thresholds['min_static'])
              and (thresholds.get('min_dynamic') is None or dynamic >= thresholds['min_dynamic']))
    if (result.get('static'), result.get('dynamic'), result.get('total'), result.get('passed')) != (static, dynamic, total, passed):
        raise AuditError('dual gate decision disagrees with evidence')
    return {'kind': 'dual_gate', 'score_valid': True, 'static': static, 'dynamic': dynamic, 'total': total,
            'passed': passed, 'status': 'passed' if passed else 'failed', 'thresholds': thresholds,
            'issues': [] if passed else ['dual gate thresholds not met']}
