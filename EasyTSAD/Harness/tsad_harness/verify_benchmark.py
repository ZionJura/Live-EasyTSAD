"""Audit the files emitted by the native and older benchmark runners."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .verify_artifacts import (
    AuditError, finite_number, incomplete, inside, json_object, object_value,
    read_bytes, read_object, relative_path, valid_digest,
)


def _numeric_metrics(value, label: str) -> None:
    # The upstream result validator requires finite numeric metric values.
    if isinstance(value, dict) and value:
        for name, item in value.items():
            _numeric_metrics(item, f"{label}.{name}")
    elif not finite_number(value):
        raise AuditError(f"missing, non-numeric or non-finite metric: {label}")


def _counts(document: dict, scored: int, evaluated: int, label: str) -> None:
    for key, expected in (("n_curves_scored", scored), ("n_curves_evaluated", evaluated)):
        if key not in document:
            continue
        if type(document[key]) is not int or document[key] != expected:
            raise AuditError(f"{label}.{key} disagrees with retained curves")


def _curve_names(value, field: str) -> set[str]:
    if not isinstance(value, list) or not all(isinstance(curve, str) and curve for curve in value):
        raise AuditError(f"{field} must contain curve names")
    if len(value) != len(set(value)):
        raise AuditError(f"duplicate curve in {field}")
    return set(value)


def _legacy_metrics(directory: Path, manifest: dict) -> dict:
    metrics = read_object(inside(directory, relative_path("metrics.json", "metrics")))
    if "summary" not in metrics:
        raise incomplete("metrics.json has no summary")
    summary = object_value(metrics["summary"], "metrics.summary")
    curves = object_value(metrics.get("per_curve", {}), "metrics.per_curve")
    skipped = _curve_names(metrics.get("skipped_all_normal", []), "metrics.skipped_all_normal")
    if not summary or not curves:
        raise incomplete("metrics.json has no evaluated curves or metric summary")
    if curves.keys() & skipped:
        raise AuditError("a curve is both evaluated and skipped")
    _numeric_metrics(summary, "metrics.summary")
    _numeric_metrics(curves, "metrics.per_curve")
    protocols = metrics.get("protocols")
    if protocols is not None and (
        not isinstance(protocols, dict) or protocols.keys() != summary.keys()
    ):
        raise AuditError("metrics.protocols disagrees with summary keys")
    if any(not isinstance(curve, dict) or curve.keys() != summary.keys() for curve in curves.values()):
        raise AuditError("per-curve protocols disagree with the summary")
    _counts(metrics, len(curves) + len(skipped), len(curves), "metrics")
    _counts(manifest, len(curves) + len(skipped), len(curves), "manifest")
    return {"n_curves_scored": len(curves) + len(skipped), "n_curves_evaluated": len(curves)}


def _native_metrics(directory: Path, manifest: dict) -> dict:
    # Native manifests point to repository-relative Results/Evals files.
    roots = ("EasyTSAD", "LiveLeaderBoard")
    root = next((p.parent for p in (directory, *directory.parents) if p.name in roots), None)
    if root is None:
        raise incomplete("native benchmark files require the repository directory layout")
    hashes = object_value(manifest.get("result_sha256", {}), "manifest.result_sha256")
    metrics = {}
    for field, filename in (("all_path", "all.json"), ("avg_path", "avg.json")):
        reference = manifest.get(field)
        if reference is None:
            raise incomplete(f"manifest has no {field}")
        rel = relative_path(reference, f"manifest.{field}")
        expected_path = ("Results", "Evals", manifest["method"], manifest["schema"],
                         manifest["dataset"], filename)
        if rel.parts != expected_path:
            raise AuditError(f"manifest.{field} disagrees with the benchmark identity")
        expected = hashes.get(field, hashes.get(reference))
        if expected is None:
            raise incomplete(f"manifest has no recorded digest for {field}")
        if not valid_digest(expected):
            raise AuditError(f"invalid SHA-256 for {field}")
        path = inside(root, rel)
        raw = read_bytes(path)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise AuditError(f"SHA-256 mismatch: {path}")
        metrics[field] = json_object(raw, str(path))
    curves = metrics["all_path"]
    summary = metrics["avg_path"]
    skipped = _curve_names(manifest.get("skipped_all_normal", []), "manifest.skipped_all_normal")
    if not curves or not summary:
        raise incomplete("native benchmark has no evaluated curves or metric summary")
    if curves.keys() & skipped:
        raise AuditError("a native curve is both evaluated and skipped")
    _numeric_metrics(curves, "all.json")
    _numeric_metrics(summary, "avg.json")
    if "scored_curves" in manifest:
        scored = _curve_names(manifest["scored_curves"], "manifest.scored_curves")
        if scored != curves.keys() | skipped:
            raise AuditError("manifest.scored_curves disagrees with retained curves")
    _counts(manifest, len(curves) + len(skipped), len(curves), "manifest")
    return {"n_curves_scored": len(curves) + len(skipped), "n_curves_evaluated": len(curves)}


def audit_benchmark(directory: Path) -> dict:
    report = {
        "status": "incomplete", "integrity_status": "incomplete",
        "recomputation_required": True, "issues": [],
    }
    try:
        manifest = read_object(inside(directory, relative_path("manifest.json", "manifest")))
        for key in ("run_id", "method", "schema", "dataset"):
            value = manifest.get(key)
            if not isinstance(value, str) or not value.strip():
                raise incomplete(f"manifest has no {key}")
            report[key] = value
        if manifest.get("status") != "success":
            raise incomplete("manifest does not record a successful benchmark")
        native = manifest.get("result_format") == "easytsad-v1"
        if manifest.get("result_format") not in (None, "easytsad-v1"):
            raise incomplete("unsupported benchmark result format")
        if native:
            report.update(_native_metrics(directory, manifest))
        else:
            report.update(_legacy_metrics(directory, manifest))
        if "total_curves" in manifest:
            total = manifest["total_curves"]
            if type(total) is not int or total != report["n_curves_scored"]:
                raise AuditError("manifest.total_curves disagrees with retained curves")
        report["integrity_status"] = "partial" if manifest.get("partial") else "passed"
        if manifest.get("partial"):
            report["issues"].append("benchmark was limited to selected curves")
        report["issues"].append("metric recomputation from scores and labels is pending")
    except AuditError as exc:
        report.update(status=exc.status, integrity_status=exc.status, issues=[str(exc)])
    return report
