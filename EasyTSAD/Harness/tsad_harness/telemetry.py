"""Sample detached evaluation groups without modifying their processes."""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import time
from pathlib import Path


SAMPLE_INTERVAL = 30
STALL_SECONDS = 900
PROGRESS_VERSION = 2


def progress_stamp(value):
    try:
        date = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return date.timestamp() if date.tzinfo is not None else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def observe_watchdog(previous, event):
    """Keep a per-dataset clock that only advances on completed work or new milestones."""
    kind, payload = event["type"], event.get("data") or {}
    watch = dict(previous or {})
    at = event.get("at")
    if progress_stamp(at) is None:
        return watch
    if kind == "dataset_started" and not watch:
        watch["lastAdvanceAt"] = at
    if kind in {"dataset_started", "labels_started", "dataset_loaded", "preprocess_started",
                "preprocess_finished", "train_started", "train_finished", "inference_started",
                "inference_finished", "curve_scored", "evaluation_started", "curve_evaluated",
                "publication_started", "dataset_finished"}:
        marker = [kind, event.get("curve")]
        if marker != watch.get("milestone"):
            watch.update(lastAdvanceAt=at, milestone=marker, steps={}, scope=None)
    if kind != "method_progress":
        return watch

    step = payload.get("step")
    unit, epoch = payload.get("unit"), payload.get("epoch")
    scope = f"{step}:{unit}"
    count, total = payload.get("completed"), payload.get("total")
    steps = dict(watch.get("steps") or {})
    previous = steps.get(scope)
    prior = (previous["count"] if previous and previous["epoch"] == epoch else None)
    invalid = payload.get("invalid_counters") or any(
        value is not None and (type(value) is not int or value < 0)
        for value in (count, total, epoch, payload.get("epochs"))
    )
    if not invalid:
        # A producer may explicitly start a new pass at zero after another
        # substage (for example a new round of AutoTSAD studies).
        invalid = ((count is not None and total is not None and count > total)
                   or (epoch is not None and payload.get("epochs") is not None and epoch > payload["epochs"])
                   or (epoch is not None and previous and previous["epoch"] is not None
                       and epoch < previous["epoch"])
                   or (prior is not None and count is not None and count < prior
                       and (count != 0 or scope == watch.get("scope"))))
    if invalid:
        watch.setdefault("anomaly", {"at": at, "curve": event.get("curve"), "phase": payload.get("phase"),
                                     "step": step, "unit": unit, "completed": count,
                                     "total": total, "epoch": epoch, "epochs": payload.get("epochs"),
                                     "previousCompleted": prior})
        return watch

    if (previous is None or (epoch is not None and previous["epoch"] is not None and epoch > previous["epoch"])
            or (count is not None and count > (prior if prior is not None else 0))):
        watch["lastAdvanceAt"] = at
    steps[scope] = {"epoch": epoch, "count": count}
    watch.update(scope=scope, steps=steps)
    return watch


def advance_progress(previous, event, dataset, run_id):
    kind, payload = event["type"], event.get("data") or {}
    previous = previous or {}
    progress = dict(previous) if kind != "dataset_started" and previous.get("runId") == run_id else {}
    if kind == "dataset_started":
        progress.update(datasetStartedAt=event.get("at"), firstScore=payload.get("first_score"),
                        publicationRecovery=payload.get("recovery", False))
    elif kind in ("curve_evaluated", "dataset_finished") and not progress.get("firstScore"):
        if payload.get("first_score"):
            progress["firstScore"] = payload["first_score"]
        elif (kind == "curve_evaluated" and "first_score" not in payload and previous.get("stage") == "curve_scored"
              and previous.get("curve") == event.get("curve") and payload.get("n_curves_scored") == 1):
            # Older runners logged an atomic score write and its validation as separate events.
            score_at = previous.get("lastProgressAt")
            if score_at:
                try:
                    elapsed = (dt.datetime.fromisoformat(score_at)
                               - dt.datetime.fromisoformat(progress["datasetStartedAt"])).total_seconds()
                except (KeyError, TypeError, ValueError):
                    elapsed = None
                progress["firstScore"] = {"at": score_at, "curve": event.get("curve"),
                                          "elapsed_s": round(max(0, elapsed), 3) if elapsed is not None else None}
    progress.update(runId=run_id, dataset=dataset, curve=event.get("curve"))
    if event.get("at"):
        progress["lastProgressAt"] = event["at"]
    if kind == "dataset_finished" and payload.get("status") in ("failed", "aborted"):
        progress["failedDuring"] = previous.get("stage")
    if kind != "method_progress":
        progress["stage"] = kind
    if kind.endswith("_started"):
        progress["phaseStartedAt"] = event.get("at")
        progress.pop("step", None)
        progress.pop("phaseElapsedSeconds", None)
    if "elapsed_s" in payload:
        progress["phaseElapsedSeconds"] = payload["elapsed_s"]
    if payload.get("device") is not None:
        progress["device"] = payload["device"]
    if "environment" in payload:
        progress["environment"] = payload["environment"]
    if kind == "method_progress":
        progress["step"] = {key: payload[key] for key in ("step", "unit", "completed", "total", "epoch", "epochs")
                            if payload.get(key) is not None}
    return progress


def _gpu_rows(query):
    try:
        result = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=3, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return [tuple(field.strip() for field in line.split(",")) for line in result.stdout.splitlines()]


def snapshot(proc_root=Path("/proc")):
    at = time.monotonic()
    groups = {}
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    page_mib = os.sysconf("SC_PAGE_SIZE") / 2**20
    for path in proc_root.glob("[0-9]*/stat"):
        try:
            prefix, stat = path.read_text().rsplit(") ", 1)
            fields = stat.split()
            state, ppid, group, session = fields[0], int(fields[1]), int(fields[2]), int(fields[3])
            if state == "Z" or group != session:
                continue
            pid, start = int(path.parent.name), int(fields[19])
            # The process stat omits work currently charged to sibling threads
            # on some Linux builds. Sum every task stat to expose true parallel
            # CPU consumption for methods such as AutoTSAD.
            cpu_ticks = 0
            for task_stat in (path.parent / "task").glob("*/stat"):
                try:
                    task_fields = task_stat.read_text().rsplit(") ", 1)[1].split()
                    cpu_ticks += sum(int(task_fields[i]) for i in (11, 12))
                except (OSError, IndexError, ValueError):
                    continue
            cpu_s = cpu_ticks / ticks_per_second
            rss_mib = max(0, int(fields[21])) * page_mib
            name = prefix.partition("(")[2]
            groups.setdefault(group, {})[pid] = (start, cpu_s, rss_mib, state, ppid, session, name)
        except (OSError, IndexError, ValueError):
            continue
    devices = _gpu_rows("--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total")
    apps = _gpu_rows("--query-compute-apps=pid,gpu_uuid,used_gpu_memory")
    return at, groups, devices, apps


def _integer(value):
    return int(value) if value.isdecimal() else None


def _field(record, index, default=None):
    return record[index] if len(record) > index else default


def _session_members(groups, root_pid, expected):
    for members in groups.values():
        root = members.get(root_pid)
        if root is not None and _field(root, 0) == expected:
            session = _field(root, 5)
            return {pid: record for group in groups.values() for pid, record in group.items()
                    if _field(record, 5) == session}
    return {}


def summarize(info, run_id, current, previous, progress, previous_report):
    at, groups, devices, apps = current
    root_pid = info.get("pid")
    try:
        expected = int(info["processIdentity"])
    except (KeyError, TypeError, ValueError):
        return None
    members = _session_members(groups, root_pid, expected)
    if not members or any(_field(v, 0, 0) < expected for v in members.values()):
        return None

    elapsed, cpu_cores = None, None
    busy_processes = []
    if previous:
        elapsed = at - previous[0]
        old = _session_members(previous[1], root_pid, expected)
        if old and elapsed > 0 and all(v[0] >= expected for v in old.values()):
            cpu_s = sum(v[1] for v in members.values())
            old_cpu_s = sum(v[1] for v in old.values())
            if cpu_s >= old_cpu_s:
                cpu_cores = round((cpu_s - old_cpu_s) / elapsed, 2)
            for pid, record in members.items():
                prior = old.get(pid)
                if prior is None or prior[0] != record[0]:
                    continue
                cores = round((record[1] - prior[1]) / elapsed, 2)
                if cores >= 0.05:
                    busy_processes.append({
                        "pid": pid, "name": _field(record, 6), "cpu_cores": cores,
                    })
            busy_processes.sort(key=lambda process: (-process["cpu_cores"], process["pid"]))

    gpus = []
    assigned = set((info.get("gpus") or "").split(","))
    for row in devices or []:
        if len(row) != 5:
            continue
        index, uuid, utilization, used, total = row
        owned = [record[2] for record in apps or [] if len(record) == 3
                 and _integer(record[0]) in members and record[1] == uuid]
        if index in assigned or uuid in assigned or owned:
            memory = [_integer(value) for value in owned]
            gpus.append({"index": index, "uuid": uuid, "device_utilization_percent": _integer(utilization),
                         "device_used_mib": _integer(used), "device_total_mib": _integer(total),
                         "process_count": None if apps is None else len(owned),
                         "process_memory_mib": None if apps is None or None in memory else sum(memory)})

    now = dt.datetime.now(dt.timezone.utc)
    annotation = {dataset: entry for dataset, entry in progress.items() if entry.get("runId") == run_id}
    last_at = max((entry.get("lastProgressAt") or "" for entry in annotation.values()), default="")
    last_at = last_at or info.get("started_at")
    silence = _age(now, last_at)
    gpu_active = any(gpu["process_count"] and (gpu["device_utilization_percent"] or 0) > 0 for gpu in gpus)
    gpu_quiet = (not (assigned - {"", "cpu"}) or (devices is not None and apps is not None and bool(gpus))) and all(
        gpu["process_count"] == 0 or gpu["device_utilization_percent"] == 0 for gpu in gpus)
    activity, quiet = "unobserved", 0
    if gpu_active or busy_processes or (cpu_cores is not None and cpu_cores >= 0.05):
        activity = "active"
    elif cpu_cores is not None and gpu_quiet:
        same_observation = previous_report and previous_report.get("runId") == run_id and previous_report.get("lastProgressAt") == last_at
        quiet = round(min(elapsed, SAMPLE_INTERVAL * 2) + (previous_report.get("quiet_s", 0) if same_observation else 0))
        activity = "suspected_stall" if silence is not None and min(quiet, silence) >= STALL_SECONDS else "quiet"
    return {"runId": run_id, "sampledAt": now.isoformat(), "elapsed_s": _age(now, info.get("started_at")),
            "lastProgressAt": last_at, "since_progress_s": silence, "activity": activity, "quiet_s": quiet,
            "cpu_cores": cpu_cores, "rss_mib": round(sum(v[2] for v in members.values()), 1),
            "process_count": len(members), "io_wait_processes": sum(_field(v, 3) == "D" for v in members.values()),
            "busy_processes": busy_processes[:3],
            "gpu_queries_available": devices is not None and apps is not None, "gpus": gpus}


def _age(now, value):
    try:
        return max(0, round((now - dt.datetime.fromisoformat(value.replace("Z", "+00:00"))).total_seconds()))
    except (AttributeError, TypeError, ValueError):
        return None
