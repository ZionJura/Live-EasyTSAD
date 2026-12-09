"""Shared, read-only artifact checks for Harness Verify."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath


class AuditError(ValueError):
    def __init__(self, message: str, *, status: str = "failed"):
        super().__init__(message)
        self.status = status


def incomplete(message: str) -> AuditError:
    return AuditError(message, status="incomplete")


def object_value(value, label: str) -> dict:
    if not isinstance(value, dict):
        raise AuditError(f"{label} must be a JSON object")
    return value


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise AuditError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str):
    raise AuditError(f"non-finite JSON number: {value}")


def json_object(raw: bytes, label: str) -> dict:
    try:
        value = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object,
                           parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise AuditError(f"invalid JSON in {label}: {exc}") from exc
    return object_value(value, label)


def read_bytes(path: Path) -> bytes:
    try:
        if not path.is_file():
            raise incomplete(f"missing file: {path}")
        return path.read_bytes()
    except OSError as exc:
        raise incomplete(f"cannot read {path}: {exc}") from exc


def read_object(path: Path) -> dict:
    return json_object(read_bytes(path), str(path))


def finite_number(value) -> bool:
    # Integers are finite and need not be converted to floats.
    return type(value) is int or (type(value) is float and math.isfinite(value))


def score_value(value) -> bool:
    return finite_number(value) and 0 <= value <= 100


def valid_digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def checked_digest(path: Path, expected) -> None:
    # File hashing follows verify_evaluation/task_binding.py.
    if not valid_digest(expected):
        raise AuditError(f"invalid SHA-256 for {path}")
    value = hashlib.sha256()
    try:
        if not path.is_file():
            raise incomplete(f"missing file: {path}")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                value.update(block)
    except OSError as exc:
        raise incomplete(f"cannot read {path}: {exc}") from exc
    if value.hexdigest() != expected:
        raise AuditError(f"SHA-256 mismatch: {path}")


def relative_path(value, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or any(c in value for c in ("\0", "\\")):
        raise AuditError(f"{label} must be a relative POSIX path")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise AuditError(f"{label} must be a relative POSIX path: {value}")
    return PurePosixPath(value)


def inside(base: Path, name: PurePosixPath) -> Path:
    try:
        path = (base / name).resolve()
    except (OSError, RuntimeError) as exc:
        raise AuditError(f"cannot resolve artifact path: {name}") from exc
    try:
        path.relative_to(base)
    except ValueError as exc:
        raise AuditError(f"artifact escapes its directory: {name}") from exc
    return path
