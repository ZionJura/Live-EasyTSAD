"""Single-writer domain state and replayable events (DSH owns conversation logs)."""
from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import uuid
import time
from pathlib import Path

from .task import now


def identity(prefix: str) -> str:
    return prefix + "_" + uuid.uuid4().hex[:16]


_EVENT_TEXT_LIMIT = 4096
_EVENT_LARGE_KEYS = {"scriptContent", "script", "stdout", "stderr"}


def _compact_event(value, key=""):
    """Keep event history bounded while preserving paths, identities and summaries."""
    if isinstance(value, dict):
        return {name: _compact_event(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_compact_event(item, key) for item in value]
    if isinstance(value, str) and (key in _EVENT_LARGE_KEYS or len(value) > _EVENT_TEXT_LIMIT):
        if len(value) > _EVENT_TEXT_LIMIT:
            return value[:_EVENT_TEXT_LIMIT] + f"\n...[truncated {len(value) - _EVENT_TEXT_LIMIT} bytes]"
    return value


class Store:
    KINDS = {"batches", "jobs", "attempts", "bindings", "diagnostics", "metrics", "cursors", "processes", "messages"}

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        self.db.row_factory = sqlite3.Row
        # DELETE journal works on the existing fuse filesystem; no WAL shared-memory dependency.
        self.db.executescript("""
            PRAGMA journal_mode=DELETE;
            PRAGMA busy_timeout=5000;
            PRAGMA foreign_keys=ON;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS objects(kind TEXT, id TEXT, body TEXT NOT NULL,
                PRIMARY KEY(kind,id));
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                at TEXT NOT NULL, type TEXT NOT NULL, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS progress_snapshots(job_id TEXT, type TEXT, seq INTEGER NOT NULL,
                PRIMARY KEY(job_id, type));
            CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, operation TEXT NOT NULL,
                input TEXT NOT NULL, result TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS memories(
                id TEXT PRIMARY KEY, kind TEXT NOT NULL,
                paradigm TEXT NOT NULL DEFAULT '', framework TEXT NOT NULL DEFAULT '',
                fingerprint TEXT NOT NULL, tags TEXT NOT NULL, summary_md TEXT NOT NULL,
                evidence_ref TEXT NOT NULL, success_count INTEGER NOT NULL DEFAULT 0,
                fail_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                UNIQUE(kind, fingerprint, paradigm, framework));
            CREATE INDEX IF NOT EXISTS memories_lookup ON memories(kind, paradigm, framework, fingerprint);
            CREATE TABLE IF NOT EXISTS leases(resource TEXT NOT NULL, owner TEXT NOT NULL,
                body TEXT NOT NULL, PRIMARY KEY(resource, owner));
        """)
        with self.transaction():
            columns = self.db.execute("PRAGMA table_info(leases)").fetchall()
            if not any(column["name"] == "owner" and column["pk"] for column in columns):
                # Keep persisted ownership while adding support for concurrent readers.
                self.db.execute("ALTER TABLE leases RENAME TO previous_leases")
                self.db.execute(
                    "CREATE TABLE leases(resource TEXT NOT NULL, owner TEXT NOT NULL, "
                    "body TEXT NOT NULL, PRIMARY KEY(resource, owner))")
                self.db.execute("INSERT INTO leases SELECT resource, owner, body FROM previous_leases")
                self.db.execute("DROP TABLE previous_leases")

    @contextlib.contextmanager
    def transaction(self):
        with self.lock:
            for attempt in range(5):
                try:
                    self.db.execute("BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError as error:
                    if "locked" not in str(error).lower() or attempt == 4:
                        raise
                    time.sleep(0.02 * (2 ** attempt))
            try:
                yield
                for attempt in range(5):
                    try:
                        self.db.execute("COMMIT")
                        break
                    except sqlite3.OperationalError as error:
                        if "locked" not in str(error).lower() or attempt == 4:
                            raise
                        time.sleep(0.02 * (2 ** attempt))
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def get(self, kind: str, key: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT body FROM objects WHERE kind=? AND id=?", (kind, key)).fetchone()
            return json.loads(row[0]) if row else None

    def all(self, kind: str) -> list[dict]:
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute(
                "SELECT body FROM objects WHERE kind=? ORDER BY rowid", (kind,))]

    def put(self, kind: str, obj: dict, *, expected_version: int | None = None) -> dict:
        if kind not in self.KINDS:
            raise ValueError(kind)
        obj = {**obj, "updatedAt": now()}
        with self.lock:
            current = self.db.execute("SELECT body FROM objects WHERE kind=? AND id=?",
                                      (kind, obj["id"])).fetchone()
            previous = json.loads(current[0]) if current else None
            expected = expected_version
            if expected is None and "expectedVersion" in obj:
                expected = obj.pop("expectedVersion")
            if expected is not None and (not previous or previous.get("version", 0) != expected):
                raise sqlite3.IntegrityError(f"stale {kind}/{obj['id']} version")
            obj["version"] = (previous.get("version", 0) + 1) if previous else 1
            payload = json.dumps(obj, ensure_ascii=False, allow_nan=False)
            for attempt in range(5):
                try:
                    self.db.execute("INSERT INTO objects VALUES(?,?,?) ON CONFLICT(kind,id) DO UPDATE SET body=excluded.body",
                                    (kind, obj["id"], payload))
                    break
                except sqlite3.OperationalError as error:
                    if "locked" not in str(error).lower() or attempt == 4:
                        raise
                    time.sleep(0.02 * (2 ** attempt))
        return obj

    def update(self, kind: str, key: str, **fields) -> dict:
        with self.lock:
            obj = self.get(kind, key)
            if obj is None:
                raise KeyError(key)
            return self.put(kind, {**obj, **fields})

    def update_active(self, kind: str, key: str, **fields) -> dict | None:
        """CAS-style worker write: user pause/cancel always wins stale worker updates."""
        with self.lock:
            current = self.get(kind, key)
            if not current or current.get("status") in ("paused", "cancelled", "failed", "done", "blocked"):
                return None
            return self.put(kind, {**current, **fields})

    def event(self, event_type: str, *, coalesce: bool = False, **data) -> int:
        data = _compact_event(data)
        if coalesce and (event_type not in {"job.progress", "experiment.method_progress"} or not data.get("jobId")):
            raise ValueError("Only job-scoped intermediate progress can be coalesced")
        payload = json.dumps(data, ensure_ascii=False, default=str, allow_nan=False)
        with self.lock:
            self.db.execute("SAVEPOINT event_write")
            try:
                if coalesce:
                    old = self.db.execute("SELECT seq FROM progress_snapshots WHERE job_id=? AND type=?",
                                          (data["jobId"], event_type)).fetchone()
                    if old:
                        self.db.execute("DELETE FROM events WHERE seq=?", (old[0],))
                cur = self.db.execute("INSERT INTO events(at,type,body) VALUES(?,?,?)", (now(), event_type, payload))
                if coalesce:
                    self.db.execute("INSERT OR REPLACE INTO progress_snapshots VALUES(?,?,?)",
                                    (data["jobId"], event_type, cur.lastrowid))
                self.db.execute("RELEASE event_write")
                return cur.lastrowid
            except BaseException:
                self.db.execute("ROLLBACK TO event_write")
                self.db.execute("RELEASE event_write")
                raise

    def events(self, after: int = 0, limit: int = 300) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM events WHERE seq>? ORDER BY seq LIMIT ?", (after, limit))
            return [{"id": r["seq"], "at": r["at"], "type": r["type"], **json.loads(r["body"])} for r in rows]

    def cursor(self) -> int:
        with self.lock:
            return self.db.execute("SELECT coalesce(max(seq),0) FROM events").fetchone()[0]

    def once(self, request_id: str, operation: str, arguments: dict, fn):
        """Call within the same transaction as object creation; different payloads conflict."""
        encoded = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        with self.transaction():
            old = self.db.execute("SELECT * FROM requests WHERE id=?", (request_id,)).fetchone()
            if old:
                if old["operation"] != operation or old["input"] != encoded:
                    raise ValueError("requestId was already used with a different request")
                return json.loads(old["result"])
            result = fn()
            self.db.execute("INSERT INTO requests VALUES(?,?,?,?)",
                            (request_id, operation, encoded, json.dumps(result, ensure_ascii=False)))
            return result

    def acquire(self, resources: list[str], owner: str, **details) -> bool:
        with self.transaction():
            for resource in resources:
                others = [json.loads(row["body"]) for row in self.db.execute(
                    "SELECT body FROM leases WHERE resource=? AND owner<>?", (resource, owner))]
                if not others:
                    continue
                if resource.startswith("environment:") and details.get("mode") == "read":
                    if all(lease.get("mode") == "read" for lease in others):
                        continue
                if resource.startswith("gpu:") and (resource[4:].isdecimal() or resource[4:].startswith("GPU-")) and details.get("gpuSlots"):
                    slots = min(details["gpuSlots"], *(lease.get("gpuSlots", 1) for lease in others))
                    if len(others) < slots:
                        continue
                return False
            for resource in resources:
                self.db.execute("INSERT OR REPLACE INTO leases VALUES(?,?,?)",
                                (resource, owner, json.dumps(details)))
            return True

    def release(self, owner: str, resources: list[str] | None = None):
        with self.lock:
            if resources is None:
                self.db.execute("DELETE FROM leases WHERE owner=?", (owner,))
            else:
                self.db.executemany("DELETE FROM leases WHERE owner=? AND resource=?",
                                    ((owner, resource) for resource in resources))

    def leases(self) -> list[dict]:
        with self.lock:
            return [{"resource": r[0], "owner": r[1], **json.loads(r[2])}
                    for r in self.db.execute("SELECT * FROM leases")]

    def close(self):
        self.db.close()
