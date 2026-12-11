"""Load versioned worker instructions and render explicitly supplied variables."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from string import Template

from .config import HARNESS_DIR

SKILLS_DIR = HARNESS_DIR / "skills"
_cache: dict[Path, tuple[tuple[int, int], str]] = {}
_lock = threading.RLock()


def load_skill(name: str, context: dict | None = None) -> str:
    root = SKILLS_DIR.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix != ".md":
        raise ValueError("Skill path must be a Markdown file inside skills/")
    with _lock:
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = _cache.get(path)
        if cached is None or cached[0] != signature:
            cached = (signature, path.read_text(encoding="utf-8"))
            _cache[path] = cached
        text = cached[1]
    if context is None:
        return text
    values = {key: json.dumps(value, ensure_ascii=False, indent=2) if isinstance(value, (dict, list)) else str(value)
              for key, value in context.items()}
    return Template(text).substitute(values)
