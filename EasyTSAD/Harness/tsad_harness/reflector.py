"""Self-reflection engine that distills recurring failures and memories into learned skills."""
from __future__ import annotations

import difflib
import json
import re
import uuid
from collections import Counter
from pathlib import Path

from .config import HARNESS_DIR, ROOT
from .task import now

ROLES = ("research", "implementer", "diagnoser", "environment")
DEFAULT_MAX_CHARS = 2000
_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")
_SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]+|api[_-]?key\s*[:=]\s*\S+)", re.I)
_WS_RE = re.compile(r"\s+")

_ACTIONABLE_HINTS = (
    (re.compile(r"missing_official_probe|official_probe\.py", re.I),
     "implementer", "Always create a self-contained `reproduction/official_probe.py` thin bridge when `upstream/` exists so Tier-2 Dynamic Dataflow Probing passes."),
    (re.compile(r"method \.venv must not be a symlink|outside its configured storage", re.I),
     "environment", "Keep method virtual environments inside the configured repository-local `runtime/method-envs/` path; avoid external `.venv` symlinks."),
    (re.compile(r"no module named ['\"]?yaml['\"]?|pyyaml", re.I),
     "environment", "Include `pyyaml` explicitly in isolated method `pyproject.toml` dependencies whenever EasyTSAD config/adapter imports require `yaml`."),
    (re.compile(r"modulenotfounderror|importerror", re.I),
     "environment", "Verify real framework + method imports inside the isolated `.venv` before finishing `RESEARCH`/`IMPLEMENT` to catch missing transitive packages early."),
    (re.compile(r"tls|handshake|eof|timed out|connect timeout|econnreset", re.I),
     "environment", "Use deterministic retries and repository-configured PyPI mirror/proxy bypass for transient download errors rather than mutating pinned dependencies."),
    (re.compile(r"context compaction failed|context[_ -]window[_ -]exceeded", re.I),
     "diagnoser", "Keep diagnostic summaries compact and evidence-focused; stale or overflowing sessions should reset cleanly rather than looping on compaction."),
    (re.compile(r"all\.json|manifest\.json|hash mismatch|sha-?256", re.I),
     "diagnoser", "Never fabricate missing `Results/Evals/.../all.json` or patch manifest hashes; let the deterministic control plane re-run `EVALUATE`."),
    (re.compile(r"nan|inf|shape|right[- ]?align|1d|score", re.I),
     "implementer", "Ensure `anomaly_score()` returns a finite, non-degenerate, right-aligned 1D array matching the test curve length before handing off to `EVALUATE`."),
)


def sanitize_lesson(text: str) -> str:
    cleaned = _SECRET_RE.sub("<redacted>", str(text or ""))
    cleaned = _PATH_RE.sub("<path>", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip(" -*•\t\r\n")
    if len(cleaned) > 220:
        cleaned = cleaned[:217].rstrip() + "..."
    return cleaned


def _normalize_key(text: str) -> str:
    low = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return " ".join(low.split()[:14])


def _role_for_memory(kind: str, text: str) -> list[str]:
    if kind == "env_recipe":
        return ["environment"]
    if kind == "adapter_prototype":
        return ["implementer"]
    if kind == "audit_pitfall":
        return ["implementer", "diagnoser"]
    if kind == "error_patch":
        return ["diagnoser"]
    low = text.lower()
    if any(k in low for k in ("hyperparam", "interface", "window", "channel", "schema")):
        return ["research"]
    return ["diagnoser"]


def _role_for_failure(category: str, text: str) -> str:
    cat = (category or "").lower()
    low = text.lower()
    if cat == "environment" or any(k in low for k in (".venv", "uv ", "pip ", "modulenotfound", "no module named")):
        return "environment"
    if any(k in low for k in ("official_probe", "anomaly_score", "adapter", "implementer")):
        return "implementer"
    if any(k in low for k in ("hyperparam", "interface", "missing_param", "channel")):
        return "research"
    return "diagnoser"


def _render_role_markdown(role: str, ranked: list[tuple[str, int]], max_chars: int) -> str:
    header = f"# Auto-Reflected Lessons ({role})\n\n"
    lines: list[str] = []
    used = len(header)
    for lesson, count in ranked:
        bullet = f"- [n={count}] {lesson}\n"
        if used + len(bullet) > max_chars:
            break
        lines.append(bullet)
        used += len(bullet)
    return (header + "".join(lines)).rstrip() + "\n" if lines else ""


def run_reflection(
    store,
    *,
    skills_dir: Path | None = None,
    archive_dir: Path | None = None,
    min_cluster: int = 2,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> dict:
    """Cluster recurring memories & failures and update skills/learned/<role>.md."""
    learned_dir = (skills_dir or (HARNESS_DIR / "skills")) / "learned"
    learned_dir.mkdir(parents=True, exist_ok=True)
    reflections_dir = archive_dir or (ROOT / "runtime" / "reflections")
    reflections_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, Counter[str]] = {role: Counter() for role in ROLES}
    canonical: dict[str, dict[str, str]] = {role: {} for role in ROLES}

    def add_signal(role: str, raw_text: str, weight: int = 1):
        if role not in counts:
            return
        matched_hint = False
        for pattern, hint_role, hint_text in _ACTIONABLE_HINTS:
            if pattern.search(raw_text):
                key = _normalize_key(hint_text)
                counts[hint_role][key] += weight
                canonical[hint_role][key] = hint_text
                matched_hint = True
        if not matched_hint:
            lesson = sanitize_lesson(raw_text)
            key = _normalize_key(lesson)
            if len(key) >= 12:
                counts[role][key] += weight
                canonical[role].setdefault(key, lesson)

    memory_count = 0
    with store.lock:
        try:
            mem_rows = list(store.db.execute(
                "SELECT kind, summary_md, success_count, fail_count FROM memories"
            ))
        except Exception:
            mem_rows = []
    for kind, summary_md, success_count, fail_count in mem_rows:
        if (fail_count or 0) >= 3:
            continue
        memory_count += 1
        weight = max(1, int(success_count or 0) + (2 if kind == "audit_pitfall" else 1))
        for role in _role_for_memory(str(kind or ""), str(summary_md or "")):
            add_signal(role, str(summary_md or ""), weight=weight)

    failure_count = 0
    for job in store.all("jobs"):
        status = job.get("status")
        if status not in ("failed", "blocked"):
            continue
        failure_count += 1
        tf = job.get("terminalFailure") or {}
        category = str(tf.get("category") or "")
        parts = [str(tf.get("summary") or tf.get("message") or job.get("reason") or "")]
        for ev in (tf.get("evidence") or [])[:2]:
            if isinstance(ev, dict) and ev.get("error"):
                parts.append(str(ev["error"])[:240])
        combined = " | ".join(p for p in parts if p)
        if combined:
            add_signal(_role_for_failure(category, combined), combined, weight=1)

    updated_roles: list[str] = []
    char_counts: dict[str, int] = {}
    diffs: dict[str, str] = {}

    for role in ROLES:
        ranked = [
            (canonical[role][k], c)
            for k, c in counts[role].most_common()
            if c >= min_cluster
        ]
        rendered = _render_role_markdown(role, ranked, max_chars=max_chars)
        target = learned_dir / f"{role}.md"
        previous = target.read_text(encoding="utf-8") if target.is_file() else ""
        if rendered and rendered != previous:
            tmp = target.with_suffix(".md.tmp")
            tmp.write_text(rendered, encoding="utf-8")
            tmp.replace(target)
            updated_roles.append(role)
            diffs[role] = "".join(difflib.unified_diff(
                previous.splitlines(keepends=True),
                rendered.splitlines(keepends=True),
                fromfile=f"learned/{role}.md (before)",
                tofile=f"learned/{role}.md (after)",
            ))
        char_counts[role] = len(rendered) if rendered else len(previous)

    stamp = now().replace(":", "").replace("-", "")
    archive_path = reflections_dir / f"{stamp}-{uuid.uuid4().hex[:8]}.json"
    record = {
        "at": now(),
        "memoryCount": memory_count,
        "failureCount": failure_count,
        "minCluster": min_cluster,
        "updatedRoles": updated_roles,
        "charCounts": char_counts,
        "diffs": diffs,
    }
    archive_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        rel_archive = archive_path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        rel_archive = archive_path.name
    return {**record, "archive": rel_archive}
