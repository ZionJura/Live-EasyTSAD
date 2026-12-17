"""Code-owned jobs, resource leases and event-triggered supervision."""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import errno
import hashlib
import json
import logging
import math
import os
import re
import signal
import shutil
import sqlite3
import subprocess
import time
import threading
import uuid
from pathlib import Path

from . import agent, environments, guard, model_transport, papers, pipeline, reflector, report, runner, telemetry, workers, fast_probe, memory
from .domain import State, advance, normalize_phase
from .config import ROOT, GPUSelectionError, HarnessError, load, reclaim_runtime_scratch
from .store import Store, identity
from .skill_loader import load_skill
from .task import Phase, Status, Task, now


class GuardViolation(HarnessError):
    pass


MAX_RUNTIME_RETRIES = 5
GPU_RETRY_SECONDS = 10
FETCH_MODEL_PROBE_INTERVAL = 60
QUEUED_STATES = {"queued", "waiting_gpu"}
log = logging.getLogger(__name__)


def dependency_finished(job):
    job = job or {}
    return job.get("status") in ("done", "failed", "cancelled") or (
        job.get("status") == "paused" and (job.get("shelvedFailure") or {}).get("category") == "oom")


def process_identity(pid: int) -> str | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        return text.rsplit(") ", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def process_tree(process):
    """Include independently launched tool servers owned by a CLI turn."""
    yield process
    for child in process.get("ownedProcesses") or []:
        yield from process_tree(child)


def worker_alive(process):
    expected = process.get("processIdentity")
    return bool(expected and process_identity(process.get("pid", 0)) == expected)


def safe_stop(info: dict, signum=signal.SIGTERM):
    pid = info.get("pid")
    expected = info.get("processIdentity")
    current = process_identity(pid) if pid else None
    if not pid or not expected or (current is not None and current != expected):
        raise HarnessError("Process identity cannot be verified; the service will not signal an unrelated process")
    # A PID/starttime match alone is insufficient if legacy state was imported incorrectly.
    if current is not None:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        if "tsad" not in cmdline or "exp" not in cmdline:
            raise HarnessError("Recorded process is not a TSAD experiment")
    elif not info.get("commandVerified"):
        raise HarnessError("Cannot verify the exited experiment launcher; leases remain held")
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signum)


class Scheduler:
    def __init__(self, store: Store, bridge):
        self.store, self.bridge = store, bridge
        self.workers: dict[str, asyncio.Task] = {}
        self.shutdown = False
        self.loop_task = None
        self.chat_cursors: dict[str, int] = {}
        self.progress_offsets: dict[str, int] = {}
        self.resource_snapshot = None
        self.previous_resource_snapshot = None
        self.resource_sample_lock = asyncio.Lock()
        self.max_papers = int(load().raw.get("interactive", {}).get("max_papers", 2))
        self.max_eval_papers = int(load().raw.get("interactive", {}).get("max_eval_papers", self.max_papers))
        self.cpu_eval_slots = max(1, int(load().raw.get("interactive", {}).get("cpu_eval_slots", 1)))
        interactive = load().raw.get("interactive", {})
        self.gpu_slots = max(1, int(interactive.get("gpu_slots_per_device", 1)))
        self.max_active_gpus = int(interactive.get("max_active_gpus", 0))
        scheduler_cfg = load().raw.get("scheduler", {})
        self.fail_fast_on_resource = scheduler_cfg.get("fail_fast_on_resource") is True
        self.strict_cuda = load().raw.get("eval", {}).get("require_cuda_execution") is True
        self.root_session = None
        self.control_locks = {}
        self.cli_cancels = {}
        self.chat_workers = set()
        self.session_locks = {}
        self.model_slots = asyncio.Semaphore(max(1, int(load().raw.get("interactive", {}).get("max_model_workers", load().raw.get("interactive", {}).get("max_model_requests", 2)))))
        self.fetch_model_probe_lock = asyncio.Lock()
        self.fetch_model_probe = None
        self.environment_condition = asyncio.Condition()
        self.environment_active = 0
        self.environment_waiting = 0
        self.environment_ceiling = max(1, int(load().raw.get("interactive", {}).get("max_environment_installs", 2)))
        self.environment_policy = store.get("cursors", "environment-policy") or {
            "id": "environment-policy", "limit": 1, "successes": 0}
        self.environment_policy["limit"] = min(self.environment_ceiling, self.environment_policy["limit"])
        self.reflection_pending = 0
        self.reflection_last = 0.0
        self.reflection_task = None

    def note_reflection_event(self):
        self.reflection_pending = getattr(self, 'reflection_pending', 0) + 1

    async def maybe_reflect(self):
        if (getattr(self, 'reflection_pending', 0) < 5 or
                (getattr(self, 'reflection_last', 0) > 0 and time.monotonic() - getattr(self, 'reflection_last', 0) < 600) or
                getattr(self, 'reflection_task', None) is not None):
            return
        count = self.reflection_pending
        self.reflection_pending -= count
        self.reflection_last = time.monotonic()
        async def run():
            try:
                from .reflector import run_reflection
                await asyncio.to_thread(run_reflection, self.store)
            except Exception:
                self.reflection_pending += count
                log.exception('Automatic reflection failed')
            finally:
                self.reflection_task = None
        self.reflection_task = asyncio.create_task(run())

    def memory_context(self, task):
        """Read optional research metadata without inventing missing classifications."""
        metadata = dict(task.spec or {})
        for key in ('source', 'interface', 'environment_evidence'):
            path = workers.layout(task)[key]
            if path.is_file():
                with contextlib.suppress(HarnessError, OSError, ValueError):
                    data = workers.parse_artifact(path, path.read_text(), key)
                    for field in ('paradigm', 'framework'):
                        if data.get(field) and not metadata.get(field):
                            metadata[field] = data[field]
        return {field: str(metadata.get(field) or '') for field in ('paradigm', 'framework')}

    def memory_inject(self, job, task, role, context):
        if role not in {'hyperparameters', 'interface', 'environment', 'implementer', 'diagnoser'}:
            return context
        context = dict(context)
        packet = context.get('diagnostic_packet') or {}
        if role == 'diagnoser' and not packet:
            packet = pipeline.diagnostic_packet(task, context.get('findings') or [])
        info = self.memory_context(task)
        found = memory.retrieve_memories(self.store, role, **info,
            fingerprint=packet.get('error_fingerprint', ''), trigger=packet.get('trigger', ''))
        if role == 'diagnoser':
            context['diagnostic_packet'] = {**packet, 'retrieved_memories': found}
        else:
            context['retrieved_memories'] = found
        if found:
            current = self.store.get('jobs', job['id']) or job
            used = dict(current.get('memoryUses') or {})
            group = 'diagnose' if role == 'diagnoser' else 'integration'
            used[group] = sorted(set(used.get(group, [])) | {item['id'] for item in found})
            self.store.update('jobs', job['id'], memoryUses=used)
        return context

    def memory_feedback(self, job_id, group, succeeded):
        job = self.store.get('jobs', job_id)
        used = dict(job.get('memoryUses') or {})
        ids = used.pop(group, [])
        if ids:
            memory.record_outcome(self.store, ids, succeeded)
            self.store.update('jobs', job_id, memoryUses=used)

    def memory_distill(self, job, task, trigger, evidence, validation, fingerprint=''):
        info = self.memory_context(task)
        memory.distill_experience(self.store, trigger=trigger, **info, fingerprint=fingerprint,
            evidence_ref=workers.relative(task.dir), evidence=evidence, validation=validation)

    def default_gate_options(self, task):
        """Build an audit when retained official Python source is available."""
        verify = load().raw.get('verify', {})
        if verify.get('enabled', True) is False:
            return None
        upstream = task.method_dir / 'upstream'
        bridge = task.method_dir / 'reproduction/official_probe.py'
        reproduced = task.method_dir / (task.method + '.py')
        if not upstream.is_dir():
            return None
        sources = sorted(p for p in upstream.rglob('*.py') if p.name != '__init__.py' and not p.is_symlink())
        if not sources:
            return None
        if not reproduced.is_file():
            raise HarnessError('Reproduced method source is missing; cannot run the reproduction gate')
        preferred = next((p for p in sources if p.stem.lower() == task.method.lower()), sources[0])
        import tomllib
        with (task.method_dir / 'config.toml').open('rb') as stream:
            params = tomllib.load(stream).get('Model_Params', {}).get('Default', {})
        options = dict(official_source=upstream, official_probe=preferred.relative_to(upstream),
                       reproduced_source=task.method_dir, reproduced_probe=reproduced.name,
                       reproduced_mode='base_method',
                       reproduced_method=task.method, reproduced_params=params,
                       config=task.method_dir / 'config.toml', output_dir=task.dir / 'reproduce-gate' / uuid.uuid4().hex)
        if bridge.is_file():
            options['official_adapter_path'] = bridge
        else:
            options['missing_official_probe'] = True
        for key in ('min_static', 'min_dynamic'):
            if key in verify:
                options[key] = verify[key]
        env_name = runner.method_env(task.method)
        if env_name:
            spec = runner._registry().get(env_name, {})
            project = ROOT / spec.get('project', f'envs/{env_name}')
            interpreter = project / ('.venv' if project.resolve() == (task.method_dir / 'environment').resolve() else 'venv') / 'bin/python'
            if interpreter.is_file():
                options.update(official_python=interpreter, reproduced_python=interpreter)
        return options

    @staticmethod
    def _verifier_hash() -> str:
        h = hashlib.sha256()
        base = Path(__file__).resolve().parent
        for name in ('verify.py', 'verify_static.py', 'verify_dynamic.py'):
            p = base / name
            if p.is_file():
                h.update(name.encode() + b':')
                h.update(p.read_bytes())
        return h.hexdigest()[:16]

    def gate_source_fingerprint(self, task, options):
        """Hash bound official/reproduced sources, bridge, config and thresholds for gate reuse."""
        import hashlib
        digest = hashlib.sha256()
        def _add_path(label, path):
            digest.update(label.encode() + b'=')
            if path and Path(path).is_file():
                digest.update(hashlib.sha256(Path(path).read_bytes()).hexdigest().encode())
            else:
                digest.update(b'MISSING')
            digest.update(b'\n')
        off_src = Path(options['official_source']) if options.get('official_source') else None
        off_probe = options.get('official_probe')
        off_file = (off_src / off_probe) if (off_src and off_probe and not callable(off_probe)) else off_src
        rep_src = Path(options['reproduced_source']) if options.get('reproduced_source') else None
        rep_probe = options.get('reproduced_probe')
        rep_file = (rep_src / rep_probe) if (rep_src and rep_probe and not callable(rep_probe)) else rep_src
        _add_path('official', off_file)
        _add_path('reproduced', rep_file)
        _add_path('bridge', options.get('official_adapter_path'))
        _add_path('config', options.get('config'))
        digest.update(json.dumps({
            'min_static': options.get('min_static'),
            'min_dynamic': options.get('min_dynamic'),
            'missing_official_probe': bool(options.get('missing_official_probe')),
        }, sort_keys=True).encode())
        return digest.hexdigest()

    def run_reproduce_gate(self, job, task, **audit_options):
        """Run the paired audit and route a rejected result to diagnosis."""
        from .verify import run_dual_gate_audit
        source_fingerprint = audit_options.pop('_source_fingerprint', None)
        output = Path(audit_options['output_dir'])
        try:
            if audit_options.pop('missing_official_probe', False):
                from .verify_static import verify_static
                try:
                    static = verify_static(audit_options['official_source'], audit_options['reproduced_source'],
                                           audit_options.get('config'))
                except Exception as error:
                    static = {'formal_static_score': None, 'score_valid': False, 'rubric_tree': {},
                              'error': f'{type(error).__name__}: {error}'}
                dynamic = {'formal_dynamic_score': 0.0, 'score_valid': False,
                           'reason': 'missing_official_probe', 'trace_match': {'reason': 'missing_official_probe'}}
                directory = output / 'verify'
                directory.mkdir(parents=True, exist_ok=True)
                (directory / 'static_verification.json').write_text(json.dumps(static, indent=2, allow_nan=False) + '\n')
                (directory / 'behavioral_verification.json').write_text(json.dumps(dynamic, indent=2) + '\n')
                outcome = {'passed': False, 'status': 'failed', 'reason': 'missing_official_probe',
                           'static': static['formal_static_score'], 'dynamic': 0.0}
                (output / 'dual_gate_result.json').write_text(json.dumps(outcome, indent=2) + '\n')
            else:
                outcome = run_dual_gate_audit(**audit_options)
        except Exception as error:
            detail = f'{type(error).__name__}: {error}'
            low_detail = detail.lower()
            is_relative_import = 'attempted relative import' in low_detail
            category = ('environment' if (not is_relative_import and (
                            isinstance(error, (OSError, TimeoutError, subprocess.TimeoutExpired))
                            or any(s in low_detail for s in ('modulenotfounderror', 'no such file', 'timed out'))))
                        else 'code_error')
            findings = [{'category': category, 'message': 'Reproduce gate execution failed',
                         'evidence': [{'file': str(output), 'error': detail}]}]
            packet = pipeline.diagnostic_packet(task, findings)
            self.change(job['id'], stage='DIAGNOSE', status='queued', authorized=True,
                        diagnosticFindings=findings, diagnosticPacket=packet, evaluationFailed=True,
                        repairTarget='IMPLEMENT', reason='Reproduce gate execution failed')
            task.set(phase=Phase.DIAGNOSE, status=Status.READY, evaluation_findings=findings,
                     diagnostic_packet=packet)
            return {'passed': False, 'status': 'failed', 'issues': [detail], 'diagnostic_packet': packet}
        if not outcome['passed']:
            static = json.loads((output / 'verify/static_verification.json').read_text())
            dynamic = json.loads((output / 'verify/behavioral_verification.json').read_text())
            findings = [{'category': 'audit_reject', 'message': 'Reproduce gate rejected',
                         'evidence': [{'file': str(output), 'rubric_tree': static['rubric_tree'],
                                       'trace_match': dynamic['trace_match'], 'decision': outcome}]}]
            packet = pipeline.diagnostic_packet(task, findings)
            self.memory_distill(job, task, 'audit_reject', findings, 'AUDIT', packet['error_fingerprint'])
            self.note_reflection_event()
            gate_record = {
                'status': 'failed', 'passed': False,
                'static': outcome.get('static'), 'dynamic': outcome.get('dynamic'),
                'reason': outcome.get('reason'), 'sourceFingerprint': source_fingerprint,
                'outputDir': workers.relative(output),
                'verifierHash': self._verifier_hash(),
            }
            self.change(job['id'], stage='DIAGNOSE', status='queued', authorized=True,
                        diagnosticFindings=findings, diagnosticPacket=packet, reproduceGate=gate_record,
                        evaluationFailed=True, repairTarget='IMPLEMENT', reason='Reproduce gate rejected')
            task.set(phase=Phase.DIAGNOSE, status=Status.READY, evaluation_findings=findings,
                     diagnostic_packet=packet)
        else:
            gate_record = {
                'status': 'passed', 'passed': True,
                'static': outcome.get('static'), 'dynamic': outcome.get('dynamic'),
                'total': outcome.get('total'), 'sourceFingerprint': source_fingerprint,
                'outputDir': workers.relative(output),
                'verifierHash': self._verifier_hash(),
            }
            self.change(job['id'], reproduceGate=gate_record)
            self.memory_distill(job, task, 'audit_pass', outcome, 'AUDIT')
        return outcome

    async def start(self):
        await asyncio.to_thread(reclaim_runtime_scratch)
        await asyncio.to_thread(self.import_legacy)
        historical_processes = self.store.all("processes")
        for job in self.store.all("jobs"):
            configurations = dict(job.get("workerConfig") or {})
            model = load().raw.get("llm", {}).get("model", "")
            for process in historical_processes:
                if process.get("jobId") != job["id"] or process.get("status") != "completed" or not process.get("maxOutputTokens"):
                    continue
                role = process.get("role")
                if not role or role.endswith(":chat"):
                    continue
                previous = configurations.get(role) or {}
                if process["maxOutputTokens"] > previous.get("maxOutputTokens", 0):
                    configurations[role] = {"maxOutputTokens": process["maxOutputTokens"], "model": model,
                                            "reason": "recovered_successful_handoff", "updatedAt": now()}
            if configurations != (job.get("workerConfig") or {}):
                job = self.store.update("jobs", job["id"], workerConfig=configurations)
            job = self.reconcile_repair_rounds(job)
            recoverable = job.get("legacy") or job.get("stage") in {"EVALUATE", "DIAGNOSE", "REPORT", "DONE"}
            if job.get("taskId") and not job.get("resultsRecovered") and recoverable and not job.get("unsupported"):
                try:
                    job = await asyncio.to_thread(self.recover_results, job, Task.open(job["taskId"]))
                except (HarnessError, OSError, ValueError) as error:
                    self.store.event("job.result_recovery_failed", jobId=job["id"],
                                     error=f"{type(error).__name__}: {error}")
            # The worker registers its ledger before receiving model input.
            # Recover it even when a crash interrupted the Store callback.
            directory = load().methods_dir / job["method"] / "reproduction/agents"
            processes = dict(job.get("workerProcesses") or {})
            for path in directory.glob("*/process.json"):
                with contextlib.suppress(OSError, ValueError):
                    process = json.loads(path.read_text())
                    role = process.get("role") or path.parent.name
                    prior = processes.get(role, {})
                    if process.get("startedAt", "") >= prior.get("startedAt", ""):
                        processes[role] = process
            for path in directory.glob("*/mcp-process.json"):
                with contextlib.suppress(OSError, ValueError):
                    process = json.loads(path.read_text())
                    if not worker_alive(process):
                        continue
                    role = process.get("role") or path.parent.name
                    prior = processes.get(role)
                    if prior and prior.get("kind") not in ("worker-tools", "worker-startup"):
                        owned = {p.get("pid"): p for p in prior.get("ownedProcesses") or []}
                        owned[process["pid"]] = process
                        processes[role] = {**prior, "ownedProcesses": list(owned.values())}
                    else:
                        processes[role] = process
            if processes != job.get("workerProcesses", {}):
                job = self.store.update("jobs", job["id"], workerProcesses=processes)
            info = job.get("evaluation")
            if not info and job.get("taskId") and (job.get("evaluationLaunching") or ("evaluationLaunching" not in job and job.get("stage") == "EVALUATE")):
                with contextlib.suppress(HarnessError, OSError, ValueError):
                    info = Task.open(job["taskId"]).state.get("eval")
                    if info:
                        job = self.store.update("jobs", job["id"], evaluation=info)
            if info:
                # Never relaunch an attempt merely because its launcher exited during restart.
                # Final manifests must be consumed by evaluate() before clearing evaluation.
                owned = [lease["resource"] for lease in self.store.leases() if lease["owner"] == job["id"]]
                resources = job.get("resources") or owned or self.evaluation_resources(job, info)
                resources = self.release_phantom_gpu_resources(job, list(resources))
                gpu_lease = {} if "gpu:cpu" in resources else (info.get("gpuLease") or self.gpu_lease_details(info.get("evaluation") or {}))
                if not self.store.acquire(resources, job["id"], recovered=True, mode="read", **gpu_lease):
                    self.store.update("jobs", job["id"], status="paused", authorized=False,
                                      reason="Recovered resource lease conflicts; inspect running jobs")
                else:
                    self.store.update("jobs", job["id"], resources=resources)
            elif job.get("status") == "running":
                processes = job.get("workerProcesses") or {}
                live = [p for process in processes.values() for p in process_tree(process) if worker_alive(p)]
                if live:
                    # A crashed service cannot prove an old write turn stopped.
                    self.store.update("jobs", job["id"], status="paused", authorized=False,
                                      reason="Recovered an active CLI worker; stop or resume it after it exits")
                else:
                    self.store.update("jobs", job["id"], status="queued")
        self.loop_task = asyncio.create_task(self.loop())

    def evaluation_resources(self, job, info):
        environment = runner.method_env(job["method"]) or job.get("environment") or job["method"]
        return ["method:" + job["method"], "environment:" + environment] + [
            "gpu:" + gpu for gpu in str(info.get("gpus") or "cpu").split(",") if gpu]

    def gpu_lease_details(self, plan):
        if self.gpu_slots <= 1:
            return {}
        return {"gpuSlots": self.gpu_slots,
                "gpuReservationMiB": int(plan.get("min_gpu_memory_mib", 0))}

    def memory_requirement(self, method, plan):
        key = f"gpu-memory:{method}:{plan['schema']}"
        history = self.store.get("cursors", key) or {}
        return max(int(plan.get("min_gpu_memory_mib", 0)), history.get("peakMiB", 0))

    def record_gpu_peaks(self, method, plan, datasets):
        key = f"gpu-memory:{method}:{plan['schema']}"
        history = self.store.get("cursors", key) or {}
        peak = history.get("peakMiB", 0)
        for dataset in datasets.values():
            if not dataset.get("run_dir"):
                continue
            try:
                info = json.loads((ROOT / dataset["run_dir"] / "gpu_memory.json").read_text())
                observed = [value for value in info.get("nvidia_smi_peak_process_used_mib", {}).values()]
                observed.extend(row.get("peak_reserved_mib", 0) for row in info.get("torch_devices", []))
                if observed:
                    peak = max(peak, math.ceil(max(observed)))
            except (OSError, ValueError, TypeError, OverflowError):
                continue
        if peak:
            self.store.put("cursors", {"id": key, "peakMiB": peak})

    def managed_gpu_leases(self):
        """Find numeric leases and identify the ones with a live evaluation."""
        leases = {}
        jobs = {}
        for lease in self.store.leases():
            gpu = lease["resource"].removeprefix("gpu:")
            if not (gpu.isdecimal() or gpu.startswith("GPU-")):
                continue
            owner = lease["owner"]
            if owner not in jobs:
                job = self.store.get("jobs", owner) or {}
                info = job.get("evaluation")
                jobs[owner] = False
                if info is not None:
                    with contextlib.suppress(HarnessError):
                        jobs[owner] = self.group_alive(info)
            leases.setdefault(gpu, []).append({**lease, "live": jobs[owner]})
        return leases

    @staticmethod
    def native_running(state):
        return bool(state.get("running") or state.get("status") in ("running", "busy", "queued")
                    or state.get("goalRunning") or state.get("queuedMessages", 0))

    async def cancel_roles(self, job_id, timeout=30):
        for (owner, _), event in list(self.cli_cancels.items()):
            if owner == job_id:
                event.set()
        current_job = self.store.get("jobs", job_id) or {}
        processes = (item for owner in (current_job.get("workerProcesses") or {}).values()
                     for item in process_tree(owner))
        for process in processes:
            if not worker_alive(process):
                continue
            pid, expected = process.get("pid"), process.get("processIdentity")
            actual = process_identity(pid) if pid else None
            if actual is not None and actual != expected:
                raise HarnessError("Worker PID was reused; refusing to signal it")
            if actual is not None:
                if not expected:
                    raise HarnessError("Cannot verify recovered CLI worker process")
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGTERM)
                deadline = time.monotonic() + timeout
                while process_identity(pid) == expected:
                    if time.monotonic() > deadline:
                        raise HarnessError("CLI worker has not exited; its write lease remains held")
                    await asyncio.sleep(.1)
        bindings = [b for b in self.store.all("bindings") if b.get("jobId") == job_id and b.get("transport") != "cli"]
        for binding in bindings:
            sid = binding["sessionId"]
            await self.bridge.call("POST", f"/sessions/{sid}/cancel", {})
            deadline = time.monotonic() + timeout
            while self.native_running(await self.bridge.call("GET", f"/sessions/{sid}")):
                if time.monotonic() >= deadline:
                    raise HarnessError("Native Agent has not become idle; write leases remain held")
                await asyncio.sleep(.1)

    async def thread(self, function, *args, **kwargs):
        # Cancellation must not leave an untracked thread mutating a method directory.
        operation = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        try:
            return await asyncio.shield(operation)
        except asyncio.CancelledError:
            await operation
            raise

    def import_legacy(self):
        for path in sorted(load().tasks_dir.glob("*/state.json")):
            if self.store.get("jobs", path.parent.name):
                continue
            try:
                t = Task.open(path.parent.name)
                active = runner.eval_alive(t)
                info = t.state.get("eval") or {}
                # Legacy processes are observed, never automatically killed/restarted on import.
                self.store.put("jobs", {"id": t.id, "method": t.method, "paper": t.spec.get("paper"),
                    "taskId": t.id, "stage": t.phase.value,
                    "status": "running" if active else "done" if t.status is Status.DONE else "paused",
                    "authorized": False, "legacy": True, "observeOnly": active, "createdAt": t.spec.get("created_at", now()),
                    "evaluation": {**info, "processIdentity": process_identity(info["pid"])} if active else None,
                    "resources": ["method:" + t.method, "environment:" + (runner.method_env(t.method) or t.method)]
                        + ["gpu:" + g for g in str(info.get("gpus", "")).split(",") if g] if active else [],
                    "diagnostics": [], "datasetResults": {}, "repairRounds": 0})
            except Exception as error:
                self.store.event("legacy.import_failed", taskId=path.parent.name, error=str(error))


    _GPU_FRAMEWORK_RE = re.compile(r"\b(?:torch|tensorflow|keras|jax|cupy|pycuda|cuda)\b", re.I)

    @classmethod
    def _method_is_cpu_only(cls, job) -> bool:
        """Return True if a method is demonstrably CPU-only (no GPU framework usage)."""
        plans = job.get("evaluationPlan") or []
        if plans and all(p.get("compute_device") == "cpu" for p in plans if isinstance(p, dict)):
            return True
        method = job.get("method")
        if not method:
            return False
        method_dir = ROOT / "EasyTSAD/Methods" / method
        interface_path = method_dir / "reproduction/interface.json"
        if interface_path.is_file():
            try:
                iface = json.loads(interface_path.read_text())
                comp = iface.get("compatibility") or {}
                if comp.get("compute_device") == "cpu":
                    return True
                if comp.get("compute_device") == "cuda":
                    return False
            except (OSError, ValueError):
                pass
        adapter = method_dir / f"{method}.py"
        if not adapter.is_file():
            return False
        try:
            text = adapter.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False
        return not bool(cls._GPU_FRAMEWORK_RE.search(text))

    def release_phantom_gpu_resources(self, job, resources: list[str]) -> list[str]:
        """Convert physical GPU leases to gpu:cpu for recovered CPU-only jobs confirmed idle on GPU."""
        gpu_res = [r for r in resources if r.startswith("gpu:") and r != "gpu:cpu" and not r.startswith("gpu:cpu:")]
        if not gpu_res or not self._method_is_cpu_only(job):
            return resources
        for res in gpu_res:
            token = res.removeprefix("gpu:")
            if runner.gpu_compute_active(token) is not False:
                return resources
        # Confirmed CPU-only and zero compute apps on the leased GPU(s).
        held_gpu = [lease["resource"] for lease in self.store.leases()
                    if lease["owner"] == job["id"] and lease["resource"] in gpu_res]
        if held_gpu:
            self.store.release(job["id"], held_gpu)
        cleaned = [r for r in resources if r not in gpu_res]
        if "gpu:cpu" not in cleaned:
            cleaned.append("gpu:cpu")
        self.store.event("scheduler.gpu_lease_reclaimed_cpu_only", jobId=job["id"], released=gpu_res)
        return cleaned

    @classmethod
    def candidate_sort_key(cls, job: dict) -> tuple:
        """Prioritize live evaluations, finish-line stages (REPORT/AUDIT/PUBLISH), and nearly-finished EVALUATE jobs."""
        active_eval = 0 if job.get("evaluation") else 1
        priority = int(job.get("queuePriority") if job.get("queuePriority") is not None else 100)
        stage = job.get("stage") or ""
        if stage in ("REPORT", "AUDIT", "PUBLISH"):
            stage_rank = 0
        elif stage == "EVALUATE":
            stage_rank = 1
        else:
            stage_rank = 2

        eval_progress_rank = (1, 0, 0)
        if stage == "EVALUATE" and active_eval == 1:
            plans = job.get("evaluationPlan") or []
            results = job.get("datasetResults") or {}
            total = sum(len(plan.get("datasets") or []) for plan in plans if isinstance(plan, dict))
            completed = sum(
                1
                for plan in plans if isinstance(plan, dict)
                for ds in (plan.get("datasets") or [])
                if results.get(cls.result_key(plan, ds, plans), {}).get("status") == "success"
            )
            if total > 0 and completed > 0:
                remaining = max(0, total - completed)
                eval_progress_rank = (0, remaining, -completed)

        wait_key = (
            job.get("gpuWaitStartedAt")
            if job.get("status") == "waiting_gpu" and job.get("gpuWaitStartedAt") is not None
            else float("inf")
        )
        return (active_eval, priority, stage_rank, eval_progress_rank, wait_key, job.get("readySince") or 0)


    @staticmethod
    def result_key(plan, dataset, plans):
        return dataset if len(plans) == 1 else f"{plan.get('dataset_type', 'UTS')}/{plan['schema']}/{dataset}"

    @classmethod
    def uses_cpu_slot(cls, job):
        for resource in job.get("resources") or []:
            if resource.startswith("gpu:"):
                return resource == "gpu:cpu" or resource.startswith("gpu:cpu:")
        if (attempt := job.get("evaluation")) and "gpus" in attempt:
            return not attempt["gpus"] or attempt["gpus"] == "cpu"
        plans = job.get("evaluationPlan") or []
        results = job.get("datasetResults") or {}
        recovery = job.get("publicationRecovery") or {}
        if recovery.get("attemptId") and recovery["attemptId"] == job.get("attemptId"):
            return True
        plan = next((plan for plan in plans if any(
            results.get(cls.result_key(plan, dataset, plans), {}).get("status") != "success"
            for dataset in plan.get("datasets", [])
        )), {})
        if plan.get("compute_device") in ("cpu", "cuda"):
            return plan["compute_device"] == "cpu"
        requested = job.get("gpus")
        if requested is None:
            requested = plan.get("gpus", "auto")
        return str(requested or "auto").strip().lower() in ("cpu", "-1")

    def recover_results(self, job, task):
        results = dict(job.get("datasetResults") or {})
        plans = job.get("evaluationPlan") or pipeline.evaluation_plan(task)
        recorded = list(results.values()) + list((job.get("evaluationStatus") or {}).get("datasets", {}).values())
        for plan in plans:
            for dataset in plan["datasets"]:
                paths = [ROOT / value["manifest"] for value in recorded if value.get("manifest")]
                if job.get("legacy"):
                    directory = runner.find_run(task.method, plan["schema"], dataset)
                    if directory:
                        paths.append(directory / "manifest.json")
                for path in paths:
                    try:
                        manifest = json.loads(path.read_text())
                    except (OSError, ValueError):
                        continue
                    if manifest.get("status") != "success" or any(manifest.get(name) != value for name, value in (
                            ("method", task.method), ("schema", plan["schema"]), ("dataset", dataset),
                            ("dataset_type", plan.get("dataset_type", "UTS")))):
                        continue
                    key = self.result_key(plan, dataset, plans)
                    results[key] = {"status": "success", "manifest": workers.relative(path),
                        "run_dir": workers.relative(path.parent), "run_id": manifest.get("run_id"),
                        "config_hash": manifest.get("config_hash"), "schema": plan["schema"],
                        "configIdentity": runner.evaluation_identity(task, plan, dataset),
                        "dataset_type": plan.get("dataset_type", "UTS"), "dataset": dataset,
                        "metrics_summary": runner.read_summary(path.parent)}
        return self.store.update("jobs", job["id"], datasetResults=results, evaluationPlan=plans, resultsRecovered=True)

    @staticmethod
    def coverage(task, *, schema=None):
        plans = pipeline.evaluation_plan(task, refresh=True, persist=False)
        if schema is not None:
            plans = [plan for plan in plans if plan["schema"] == schema]
            if not plans:
                raise HarnessError(f"No evaluation plan supports schema {schema}")
        found = runner.completed_evaluations(task, plans)
        rows = [{"datasetType": plan.get("dataset_type", "UTS"), "schema": plan["schema"],
                 "complete": [d for d in plan["datasets"] if (plan["schema"], d) in found],
                 "missing": [d for d in plan["datasets"] if (plan["schema"], d) not in found]}
                for plan in plans]
        results = {Scheduler.result_key(plan, d, plans): found[plan["schema"], d]
                   for plan in plans for d in plan["datasets"] if (plan["schema"], d) in found}
        return plans, results, rows

    async def apply_backfill(self, job, task):
        schema = job.get("backfillSchema")
        options = {"schema": schema} if schema else {}
        plans, results, _ = await self.thread(self.coverage, task, **options)
        stage = "RESEARCH" if job.get("environmentError") else "EVALUATE"
        task.set(phase=Phase(stage), status=Status.READY, eval=None,
                 **({} if schema else {"evaluation_plan": plans}))
        return self.change(job["id"], stage=stage, evaluationPlan=plans, datasetResults=results,
                           backfillSchema=None,
                           resultsRecovered=True, backfillRequested=False,
                           # A backfill explicitly re-audits coverage. Do not
                           # re-import an older legacy manifest after the audit.
                           legacy=False)

    def batches(self, papers_input: list, request_id: str, session_id=None, start=True, *, skip_existing=False, **options):
        if not papers_input or len(papers_input) > 100:
            raise HarnessError("Provide 1–100 papers")
        args = {"papers": papers_input, "sessionId": session_id, "start": start, **options}
        if skip_existing:
            args["skipExisting"] = True
        def create():
            batch_id = identity("batch")
            batch = {"id": batch_id, "papers": papers_input, "status": "queued" if start else "paused",
                     "sessionId": session_id, "createdAt": now(), "jobs": [], "sequential": options.get("sequential", False)}
            if skip_existing:
                known = {job.get("method") for job in self.store.all("jobs")}
                methods_dir = load().methods_dir
                batch["papers"] = []
                batch["skippedExisting"] = []
            for value in papers_input:
                paper = value if isinstance(value, dict) else {"input": str(value).strip()}
                if not any(paper.get(k) for k in ("input", "arxiv", "title", "pdf", "url", "taskId")):
                    raise HarnessError("Each paper needs input, arxiv, title, pdf, url or taskId")
                name = paper.get("name") or paper.get("taskId") or ("Paper" + hashlib.sha256(
                    json.dumps(paper, sort_keys=True).encode()).hexdigest()[:12])
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name):
                    raise HarnessError("Method names must be valid EasyTSAD class names")
                if skip_existing:
                    if name in known or (methods_dir / name).exists():
                        batch["skippedExisting"].append(name)
                        continue
                    known.add(name)
                    batch["papers"].append(paper)
                elif any(j.get("method") == name and j["status"] not in ("done", "cancelled", "failed")
                         for j in self.store.all("jobs")):
                    raise HarnessError(f"An active job already owns method {name}")
                job_id = name if not self.store.get("jobs", name) else identity(name)
                job = {"id": job_id, "batchId": batch_id, "method": name, "paper": paper,
                       "stage": "FETCH", "status": "queued" if start else "paused", "authorized": start,
                       "createdAt": now(), "sessionId": session_id, "repairRounds": 0,
                       "datasetResults": {}, "diagnostics": [], "evaluationLaunching": False, **options,
                       "environment": "tsad_" + name.lower()[:36] + "_" + hashlib.sha256(job_id.encode()).hexdigest()[:8]}
                if paper.get("taskId"):
                    t = Task.open(paper["taskId"])
                    job.update(taskId=t.id, stage=t.phase.value)
                if options.get("evaluation"):
                    job["evaluationPlan"] = [{**load()["eval"], **options["evaluation"]}]
                if options.get("sequential") and batch["jobs"]:
                    job["afterJobs"] = [batch["jobs"][-1]]
                job["stageClockAt"] = time.time()
                self.store.put("jobs", job)
                batch["jobs"].append(job_id)
                self.store.event("job.created", jobId=job_id, batchId=batch_id, job=job)
            if not batch["jobs"]:
                return {"jobs": [], "skippedExisting": batch["skippedExisting"]}
            self.store.put("batches", batch)
            self.store.event("batch.created", batchId=batch_id, batch=batch)
            return batch
        return self.store.once(request_id, "batch.create", args, create)

    async def control(self, job_id, action, body):
        async with self.control_locks.setdefault(job_id, asyncio.Lock()):
            return await self._control(job_id, action, body)

    async def _control(self, job_id, action, body):
        job = self.store.get("jobs", job_id)
        if job is None:
            raise HarnessError("Unknown job " + job_id)
        if action == "cleanup-runtime":
            if job.get("status") != "done" or not job.get("taskId"):
                raise HarnessError("Runtime cleanup requires a completed job")
            task = Task.open(job["taskId"])
            await self.cleanup_completed_runtime(job, task)
            return self.store.get("jobs", job_id)
        if action == "backfill":
            if not job.get("taskId"):
                raise HarnessError("Backfill requires an existing supported integration")
            task = Task.open(job["taskId"])
            if not (task.method_dir / f"{task.method}.py").is_file():
                raise HarnessError("Backfill requires an existing method adapter")
            if job.get("unsupported"):
                await self.thread(pipeline.evaluation_plan, task, refresh=True, persist=False)
                job["unsupported"] = False
            schema = body.get("schema")
            if schema is not None:
                plans = await self.thread(pipeline.evaluation_plan, task, refresh=True, persist=False)
                if not any(plan["schema"] == schema for plan in plans):
                    raise HarnessError(f"No evaluation plan supports schema {schema}")
            job.update(backfillRequested=True, backfillSchema=schema, datasetResults={}, resultsRecovered=False,
                       legacy=False)
            if job.get("status") in ("done", "failed", "paused", "cancelled", "blocked"):
                job.update(status="queued", authorized=True, reason="", nextRunAt=0, until=None,
                           environmentRepairs=0, environmentRecovery=None, gpuWaitStartedAt=None,
                           gpuFeedback=None, publicationRecovery=None, terminalFailure=None, repairRounds=0,
                           runtimeRetryKey=None, runtimeRetries=0, runtimeRetryCounts={}, shelvedFailure=None)
        elif action in ("run", "resume", "retry"):
            if action == "resume" and job.get("status") == "failed" and job.get("runtimeRetryKey"):
                counts = dict(job.get("runtimeRetryCounts") or {})
                counts.pop(job["runtimeRetryKey"], None)
                job.update(runtimeRetries=0, runtimeRetryKey=None, runtimeRetryCounts=counts)
            if "afterJobs" in body:
                job["afterJobs"] = body["afterJobs"]
            if job.get("evaluation"):
                # Persisted attempts always resume observation; even an exited process may
                # have completed valid manifests not yet consumed by the scheduler.
                job["stage"] = "EVALUATE"
            elif action == "retry" and job["status"] in ("done", "cancelled", "failed"):
                if not job.get("terminalFailure"):
                    job.update(datasetResults={}, stage="IMPLEMENT", repairRounds=0, attemptId=None, resultsRecovered=True)
                job.update(runtimeRetries=0, runtimeRetryKey=None, runtimeRetryCounts={})
            observer = self.workers.get(job_id)
            observing = (job.get("evaluation")
                         and observer is not None and not observer.done())
            status = "running" if observing else "queued"
            job.pop("observeOnly", None)
            job.update(self.timing_transition(job, job["stage"], status))
            if job["status"] in ("failed", "paused", "cancelled"):
                job.update(terminalFailure=None, gpuWaitStartedAt=None)
                if job.get("fetchModelWaitStartedAt") is not None:
                    job["fetchModelWaitStartedAt"] = time.time()
            job.update(status=status, authorized=True, reason="", until=body.get("until"),
                       gpus=body.get("gpus", job.get("gpus")), nextRunAt=0, shelvedFailure=None)
        elif action in ("pause", "stop"):
            # Authoritative intent is committed before awaiting any asynchronous stop.
            job = self.store.update("jobs", job_id,
                status="paused" if action == "pause" else "cancelled", authorized=False,
                evaluationTelemetry=None)
            worker = self.workers.get(job_id)
            if worker and worker is not asyncio.current_task() and not worker.done():
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            job = self.store.get("jobs", job_id)
            try:
                await self.cancel_roles(job_id)
                info = job.get("evaluation")
                if info:
                    if self.group_alive(info):
                        safe_stop(info)
                        await self.wait_exit(info, timeout=30)
                    job.update(evaluation=None, resources=[])
                    if job.get("taskId"):
                        Task.open(job["taskId"]).set(eval=None)
                self.store.release(job_id)
            except BaseException as error:
                self.store.update("jobs", job_id, reason=str(error)[:2000])
                raise
        elif action == "correct":
            note = body.get("message") or body.get("note") or body.get("text")
            if not note:
                raise HarnessError("Correction message is required")
            diagnostic = self.diagnose(job_id, {"category": "human_correction", "message": note,
                                               "action": "report_only", "evidence": []})
            if job.get("taskId"):
                task = Task.open(job["taskId"])
                with open(task.dir / "corrections.jsonl", "a") as out:
                    out.write(json.dumps({"id": diagnostic["id"], "at": now(), "note": note,
                        "target_phase": "IMPLEMENT", "author": body.get("author", "user")}, ensure_ascii=False) + "\n")
            if body.get("run") or body.get("phase"):
                await self._control(job_id, "pause", {})
                job = self.store.get("jobs", job_id)
                job.update(stage=body.get("phase") or "IMPLEMENT", status="queued", authorized=True,
                           evaluation=None, attemptId=None, terminalFailure=None, unsupported=False, reason="")
        else:
            raise HarnessError("Unknown job action " + action)
        result = self.store.put("jobs", job)
        self.store.event("job." + action, jobId=job_id, job=result)
        return result

    def diagnose(self, job_id, body):
        job = self.store.get("jobs", job_id)
        if not job:
            raise HarnessError("Unknown job")
        evidence = body.get("evidence") or []
        category = body.get("category", "observation")
        permitted = category in ("dimension", "alignment", "preprocessing", "interface", "execution", "oom", "environment")
        action = "repair" if permitted and workers.repair_evidence(evidence) and body.get("action") == "repair" else "report_only"
        result = self.store.put("diagnostics", {**body, "id": identity("diag"), "jobId": job_id,
            "attemptId": job.get("attemptId"), "createdAt": now(), "category": category,
            "evidence": evidence, "action": action})
        if job.get("taskId"):
            task = Task.open(job["taskId"])
            path = task.method_dir / "reproduction/diagnostics.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as stream:
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        self.store.event("diagnostic.created", jobId=job_id, diagnostic=result)
        return result

    @staticmethod
    def group_alive(info):
        pid, expected = info.get("pid"), info.get("processIdentity")
        if not pid or not expected:
            raise HarnessError("Cannot verify experiment process identity; leases remain held")
        current = process_identity(pid)
        if current is not None and current != expected:
            raise HarnessError("Experiment PID was reused; leases remain held for inspection")
        # Check the entire original session/process group, not just the launcher.
        for path in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = path.read_text().rsplit(") ", 1)[1].split()
                if fields[0] != "Z" and int(fields[2]) == pid and int(fields[3]) == pid:
                    if int(fields[19]) < int(expected):
                        raise HarnessError("Unverifiable process group member")
                    return True
            except (OSError, IndexError, ValueError):
                continue
        return False

    async def wait_exit(self, info, timeout):
        deadline = time.monotonic() + timeout
        while self.group_alive(info):
            if time.monotonic() >= deadline:
                raise HarnessError("Training process group has not exited; method and GPU leases remain held")
            await asyncio.sleep(.2)

    async def loop(self):
        while not self.shutdown:
            try:
                await self.maybe_reflect()
                await self.poll_chats()
                for job_id, task in list(self.workers.items()):
                    if task.done():
                        with contextlib.suppress(asyncio.CancelledError):
                            error = task.exception()
                            if error:
                                self.store.event("scheduler.error", jobId=job_id, error=str(error))
                        del self.workers[job_id]
                jobs = self.store.all("jobs")
                candidates = [j for j in jobs if j["status"] in ("queued", "running", "waiting_gpu")
                              and not j.get("observeOnly")]
                # Observe recovered evaluations first, then prioritize queuePriority,
                # finish-line stages (REPORT/AUDIT/PUBLISH), and nearly-finished EVALUATE jobs.
                candidates.sort(key=self.candidate_sort_key)
                active = [job for job in jobs if job["id"] in self.workers]
                evaluations = [job for job in active if job.get("stage") == "EVALUATE"]
                cpu_evaluation_slots = sum(self.uses_cpu_slot(job) for job in evaluations)
                gpu_evaluation_slots = len(evaluations) - cpu_evaluation_slots
                reproduction_slots = len(active) - len(evaluations)
                for job in candidates:
                    if job["id"] in self.workers:
                        continue
                    if job.get("nextRunAt", 0) > time.time():
                        continue
                    if any(not dependency_finished(self.store.get("jobs", dependency))
                           for dependency in job.get("afterJobs", [])):
                        continue
                    if job.get("stage") == "EVALUATE":
                        recovering = bool(job.get("evaluation"))
                        if self.uses_cpu_slot(job):
                            if cpu_evaluation_slots >= self.cpu_eval_slots and not recovering:
                                continue
                            cpu_evaluation_slots += 1
                        else:
                            if gpu_evaluation_slots >= self.max_eval_papers and not recovering:
                                continue
                            gpu_evaluation_slots += 1
                    else:
                        if reproduction_slots >= self.max_papers:
                            continue
                        reproduction_slots += 1
                    self.workers[job["id"]] = asyncio.create_task(self.work(job["id"]))
                # Imported live jobs remain visible, with their results streamed, without taking over ownership.
                for job in jobs:
                    if job.get("evaluation") and job.get("observeOnly") \
                            and job["status"] == "running" and job["id"] not in self.workers:
                        await self.poll_progress(job)
                for batch in self.store.all("batches"):
                    members = [self.store.get("jobs", i) for i in batch["jobs"]]
                    status = "done" if all(j["status"] in ("done", "failed", "cancelled") for j in members) else "running" if any(j["status"] in ("running", "queued", "waiting_gpu") for j in members) else "paused"
                    if batch["status"] != status:
                        self.store.update("batches", batch["id"], status=status)
                        self.store.event("batch.updated", batchId=batch["id"], status=status)
            except Exception as error:
                try:
                    self.store.event("scheduler.error", error=str(error))
                except sqlite3.OperationalError:
                    # SQLite needs room to create a journal. Keep polling so a
                    # temporary storage failure doesn't stop the scheduler.
                    log.exception("Cannot record scheduler error: %s", error)
            await asyncio.sleep(.5)

    async def poll_chats(self):
        if self.bridge.error:
            return
        for binding in self.store.all("bindings"):
            if binding.get("transport") == "cli":
                continue
            sid = binding["sessionId"]
            try:
                after = binding.get("eventCursor", 0)
                reply = await self.bridge.call("GET", f"/sessions/{sid}/events?after={after}&epoch={binding.get('eventEpoch', '')}", timeout=2)
                events = reply.get("events", [])
                if events:
                    with self.store.transaction():
                        for event in events:
                            self.store.event("session.event", sessionId=sid, jobId=binding.get("jobId"), data=event)
                        self.store.update("bindings", binding["id"], eventCursor=reply.get("cursor", events[-1].get("seq", after)), eventEpoch=reply.get("epoch", ""))
                elif reply.get("reset"):
                    self.store.update("bindings", binding["id"], eventCursor=reply.get("cursor", 0), eventEpoch=reply.get("epoch", ""))
                    self.store.event("session.snapshot_required", sessionId=sid)
            except Exception:
                continue

    async def root(self):
        if self.root_session:
            return self.root_session
        previous = next((b for b in self.store.all("bindings") if b.get("role") == "coordinator"), None)
        if previous:
            self.root_session = previous["sessionId"]
        else:
            result = await self.bridge.call("POST", "/sessions", {"title": "TSAD Coordinator", "cwd": str(ROOT),
                "systemPrompt": "You are the TSAD coordinator. Ordinary messages are normal conversation. Explicit reproduction requests may call tsad_reproduce with structured papers. Never start an experiment from an ambiguous general question. Domain jobs own training, resource allocation and publication. The fixed workflow uses short CLI workers; report actual controller events."})
            self.root_session = result.get("sessionId") or result["id"]
            self.bind(self.root_session, "coordinator")
        return self.root_session

    def bind(self, session_id, role, job_id=None, parent=None):
        return self.store.put("bindings", {"id": session_id, "sessionId": session_id, "role": role,
            "jobId": job_id, "parentSessionId": parent, "createdAt": now(), "eventCursor": 0})

    @staticmethod
    def timing_transition(job, stage, status):
        previous_stage, previous_status = job.get("stage"), job["status"]
        at = time.time()
        started = job.get("stageClockAt")
        if started is not None and (previous_stage, previous_status) == (stage, status):
            return {}
        timings = dict(job.get("stageTimings") or {})
        if previous_stage and started is not None and previous_status in QUEUED_STATES | {"running"}:
            entry = dict(timings.get(previous_stage) or {})
            metric = "runSeconds" if previous_status == "running" else "queueSeconds"
            entry[metric] = entry.get(metric, 0) + max(0, at - started)
            timings[previous_stage] = entry
        return {"stageClockAt": at, "stageTimings": timings}

    def change(self, job_id, *, failure=None, **fields):
        current = self.store.get("jobs", job_id)
        if current is None:
            raise asyncio.CancelledError()
        fields.update(self.timing_transition(current, fields.get("stage", current.get("stage")),
                                            fields.get("status", current["status"])))
        if failure and not current.get("firstFailure"):
            fields["firstFailure"] = {"stage": current.get("stage"), "at": now(),
                                      **{key: failure[key] for key in ("category", "message", "evidence")}}
        job = self.store.update_active("jobs", job_id, **fields)
        if job is None:
            raise asyncio.CancelledError()
        self.store.event("job.updated", jobId=job_id, job=job)
        if fields.get('status') in ('failed', 'blocked') and fields['status'] != current.get('status'):
            self.note_reflection_event()
        return job

    def record_evaluation_status(self, job_id, state, *, changed):
        # Keep the full status in the job. Event subscribers only need the
        # changed evaluation state or a heartbeat, not every worker artifact.
        with self.store.transaction():
            heartbeat = now()
            job = self.store.update_active("jobs", job_id, heartbeat=heartbeat, evaluationStatus=state)
            if job is None:
                raise asyncio.CancelledError()
            if changed:
                self.store.event("job.evaluation", jobId=job_id, heartbeat=heartbeat, evaluationStatus=state)
            else:
                self.store.event("job.heartbeat", jobId=job_id, heartbeat=heartbeat)

    @staticmethod
    def failure_record(job, category, message):
        evidence = {"error": message[:2000]}
        if job.get("taskId"):
            evidence["file"] = workers.relative(load().tasks_dir / job["taskId"] / "journal.jsonl")
        return {"category": category, "message": message[:2000], "evidence": [evidence]}

    def fail_job(self, job_id, reason, category, evidence=None, **details):
        current = self.store.get("jobs", job_id)
        finding = self.failure_record(current, category, reason)
        if evidence:
            finding["evidence"] = evidence
        failure = {"stage": current["stage"], "at": now(), **finding, **details}
        self.change(job_id, status="failed", authorized=False, reason=finding["message"],
                    unsupported=bool(details.get("unsupported")), failure=finding, terminalFailure=failure)
        if current.get("taskId"):
            with contextlib.suppress(OSError):
                task = Task.open(current["taskId"])
                task.set(status=Status.FAILED, reason=finding["message"])
                task.log("scheduler/terminal_failure", **{k: v for k, v in failure.items() if k != "at"})
        self.note_reflection_event()

    def wait_for_gpu(self, job_id, reason):
        job = self.store.get("jobs", job_id)
        checked_at = time.time()
        attempt_id = job.get("attemptId") or (job.get("evaluation") or {}).get("attempt_id") or "pending"
        started = job.get("gpuWaitStartedAt") if job.get("gpuWaitAttemptId") in (None, attempt_id) else None
        if started is None:
            started = checked_at
        hours = float(load()["budget"].get("gpu_wait_hours", 24))
        deadline = started + hours * 3600
        retry_at = min(checked_at + GPU_RETRY_SECONDS, deadline)
        if checked_at >= deadline:
            self.fail_job(job_id, f"GPU wait exceeded {hours:g} hours: {reason}", "gpu_wait_timeout")
        elif job["status"] != "waiting_gpu" or job.get("reason") != reason or job.get("gpuWaitStartedAt") is None:
            self.change(job_id, status="waiting_gpu", reason=reason, gpuWaitStartedAt=started,
                        gpuWaitAttemptId=attempt_id, nextRunAt=retry_at)
        else:
            # Keep the wait state durable and let other candidates use this slot.
            self.store.update_active("jobs", job_id, nextRunAt=retry_at, gpuWaitAttemptId=attempt_id)

    def _record_worker_process(self, job_id, role, process):
        current = self.store.get("jobs", job_id)
        if not current:
            return
        processes = {**current.get("workerProcesses", {}), role: process}
        updates = {"workerProcesses": processes}
        if role in ("hyperparameters", "interface", "environment"):
            branches = dict(current.get("branches") or {})
            branches[role] = {"status": process["status"], "sessionId": process.get("sessionId"),
                              "artifact": workers.relative(workers.layout(Task.open(current["taskId"]))[role]),
                              "reason": process.get("error", "")}
            updates["branches"] = branches
        self.store.update("jobs", job_id, **updates)
        process_id = process.get("id") or f"{job_id}:{role}:{process.get('runId', process.get('pid'))}"
        self.store.put("processes", {**process, "id": process_id, "jobId": job_id, "role": role})
        sid = process.get("sessionId")
        if sid:
            binding = self.store.get("bindings", sid) or {"id": sid, "sessionId": sid,
                "jobId": job_id, "role": role, "transport": "cli", "createdAt": now(), "eventCursor": 0}
            binding.update(process=process, status=process["status"], stepCount=process.get("steps", 0),
                           eventsPath=process.get("log"), title=f"{current['method']}: {role}")
            if process["status"] == "completed":
                binding["completedStageToken"] = process.get("stageToken")
            self.store.put("bindings", binding)
        self.store.event("worker.process", jobId=job_id, role=role, process=process)

    async def run_worker(self, job, task, role, context=None, *, read_only=False, message=None):
        async with self.session_locks.setdefault((job["id"], role), asyncio.Lock()):
            async with self.session_locks.setdefault((job["id"], "guard-baseline"), asyncio.Lock()):
                await self.thread(guard.baseline, task)
            async with self.model_slots:
                try:
                    return await self._run_worker(job, task, role, context, read_only=read_only, message=message)
                finally:
                    changes = await self.thread(guard.check, task)
                    if changes:
                        raise GuardViolation(guard.restore_hint(changes, task.id))

    async def _run_worker(self, job, task, role, context=None, *, read_only=False, message=None):
        slot = role + ":chat" if read_only else role
        token = f"{job['stage']}:{job.get('attemptId') or 'initial'}:{job.get('repairRounds', 0)}"
        current_job = self.store.get("jobs", job["id"])
        previous = (current_job.get("workerProcesses") or {}).get(role, {})
        if read_only:
            token = "chat:" + identity("turn")
        if any(worker_alive(process) for process in process_tree(previous)):
            raise HarnessError(f"The {role} CLI worker or its tool server is still running; refusing a duplicate turn")
        handoff_error = None
        researching = role in ("hyperparameters", "interface", "environment")
        refresh_environment = role == "environment" and current_job.get("environmentError")
        if (not read_only and not refresh_environment and previous.get("kind") not in ("worker-startup", "worker-tools")
                and previous.get("status") == "completed" and (previous.get("stageToken") == token or researching)):
            try:
                validated = workers.validate(task, role)
            except (HarnessError, ValueError, OSError) as error:
                handoff_error = str(error)[:2000]
            else:
                self._record_worker_process(job["id"], role, previous)
                return validated
        loop = asyncio.get_running_loop()
        cancel = threading.Event()
        self.cli_cancels[job["id"], slot] = cancel

        def dispatch(function, *args):
            # Workers never write Store. Marshal state/event writes to its owner loop
            # and wait for durable process registration before delivering model input.
            future = concurrent.futures.Future()
            def invoke():
                try:
                    future.set_result(function(*args))
                except BaseException as error:
                    future.set_exception(error)
            loop.call_soon_threadsafe(invoke)
            return future.result()

        def record_event(event):
            latest = (self.store.get("jobs", job["id"]).get("workerProcesses") or {}).get(role, {})
            sid = latest.get("sessionId")
            self.store.event("session.event", sessionId=sid, jobId=job["id"], role=role, data=event)
            if sid and event.get("type") == "status" and event.get("phase") == "step_start":
                binding = self.store.get("bindings", sid)
                if binding:
                    self.store.update("bindings", sid, stepCount=binding.get("stepCount", 0) + 1)

        queued = [row for row in self.store.all("messages") if row.get("jobId") == job["id"] and
                  row.get("role") == role and row.get("status") == "queued"] if not read_only else []
        combined = {**(context or {}), "user_messages": [row["text"] for row in queued]}
        if refresh_environment:
            combined["installation_error"] = current_job["environmentError"]
        if role == "diagnoser":
            combined["human_corrections"] = task.read_jsonl(task.dir / "corrections.jsonl")[-5:]
        combined = self.memory_inject(current_job, task, role, combined) if not read_only else combined
        prompts = workers.prompt(task, role, combined)
        if handoff_error:
            prompts += (
                "\nYour previous handoff could not be read by the controller: " + handoff_error
                + load_skill("fragments/scheduler-2.md"))
        if previous.get("reason") == "max-tokens":
            prompts += (
                load_skill("fragments/scheduler-0.md"))
        recovery = dict((current_job.get("workerRecovery") or {}).get(role) or {})
        if recovery.get("stageToken") != token:
            recovery = {"stageToken": token, "outputLimits": 0, "noProgress": 0, "freshSessions": 0}
            if previous.get("reason") == "max-tokens" and previous.get("stageToken") == token:
                recovery.update(outputLimits=1, noProgress=int(not previous.get("toolCalls")))
        llm = load().raw.get("llm", {})
        base_tokens = int(llm.get("max_output_tokens", 8192))
        limit_tokens = max(base_tokens, int(llm.get("max_recovery_output_tokens", 32768)))
        learned = (current_job.get("workerConfig") or {}).get(role) or {}
        learned_tokens = learned.get("maxOutputTokens", base_tokens) if learned.get("model", "") == llm.get("model", "") else base_tokens
        if previous.get("status") == "completed":
            learned_tokens = max(learned_tokens, previous.get("maxOutputTokens") or base_tokens)
        output_tokens = min(limit_tokens, max(learned_tokens, base_tokens * 2 ** min(recovery["outputLimits"], 2)))
        fresh_session = (not read_only and recovery["noProgress"] >= 2 and recovery["freshSessions"] < 2)
        assigned = workers.write_paths(task, role)
        before = {str(path): (path.stat().st_mtime_ns, path.stat().st_size) for path in assigned if path.is_file()}
        if fresh_session:
            recovery.update(freshSessions=recovery["freshSessions"] + 1, noProgress=0)
            self.store.update("jobs", job["id"], workerRecovery={**(current_job.get("workerRecovery") or {}), role: recovery})
            task.log("worker/recovery", role=role, action="fresh_session", previous_session=previous.get("sessionId"),
                     max_output_tokens=output_tokens, existing_files=list(before))
            prompts += load_skill("fragments/scheduler-1.md")
        if read_only:
            prompts = load_skill("fragments/scheduler-3.md") + str(message or "")
        for row in queued:
            self.store.update("messages", row["id"], status="delivering")
        operation = asyncio.create_task(asyncio.to_thread(agent.run_agent, task, prompts, label=role,
            role=role, session_id=None if fresh_session else previous.get("sessionId"), cancel=cancel,
            stage_token=token, write_enabled=not read_only,
            max_output_tokens=output_tokens, fresh_session=fresh_session,
            on_process=lambda process: dispatch(self._record_worker_process, job["id"], slot, process),
            on_event=lambda event: dispatch(record_event, event)))
        try:
            result = await asyncio.shield(operation)
            recovered_handoff = None
            if not result.ok:
                if result.reason == "max-tokens":
                    after = {str(path): (path.stat().st_mtime_ns, path.stat().st_size) for path in assigned if path.is_file()}
                    changed = after != before
                    recovery.update(outputLimits=recovery["outputLimits"] + 1,
                                    noProgress=0 if changed else recovery["noProgress"] + 1,
                                    toolCalls=result.tool_calls, filesChanged=changed)
                    latest = self.store.get("jobs", job["id"])
                    configuration = {"maxOutputTokens": min(limit_tokens, output_tokens * 2),
                                     "model": llm.get("model", ""), "reason": "output_limit", "updatedAt": now()}
                    self.store.update("jobs", job["id"], workerRecovery={**(latest.get("workerRecovery") or {}), role: recovery},
                                      workerConfig={**(latest.get("workerConfig") or {}), role: configuration})
                    task.log("worker/recovery", role=role, action="output_limit", **recovery,
                             max_output_tokens=output_tokens)
                    if role == "implementer" and changed:
                        with contextlib.suppress(HarnessError, ValueError, OSError):
                            delivered = workers.validate(task, role)
                            self.store.event("worker.handoff_recovered", jobId=job["id"], role=role, files=delivered)
                            recovered_handoff = delivered
                    if recovered_handoff is None:
                        raise agent.WorkerOutputLimitError(f"{role}: model output limit; adapt output budget/session from recorded file progress")
                elif re.search(r"(?:API error|HTTP|status(?: code)?)[^\n]{0,30}\b(?:429|5\d\d)\b|Upstream connection|connection reset|ECONNRESET|\bEPIPE\b|broken pipe|ETIMEDOUT|\b502\b|Request timed out|Connect Timeout|ReadTimeout|ConnectError|socket hang up|TLS handshake|UND_ERR_SOCKET|other side closed", result.error, re.I):
                    raise agent.WorkerTransportError(f"{role}: model transport: {result.error[-2000:]}")
                elif not result.reached_model and result.reason != "aborted":
                    raise agent.WorkerStartupError(f"{role}: runtime startup: {result.error[-2000:]}")
                elif recovered_handoff is None:
                    raise HarnessError(f"{role}: {result.reason}: {result.error[-2000:]}")
            if recovered_handoff is not None:
                validated = recovered_handoff
            elif read_only:
                validated = {"finalText": result.final_text, "sessionId": result.session_id}
            else:
                try:
                    validated = workers.validate(task, role)
                except (HarnessError, ValueError, OSError) as error:
                    changed = any(path.is_file() and before.get(str(path)) !=
                                  (path.stat().st_mtime_ns, path.stat().st_size) for path in assigned)
                    recovery["noProgress"] = 0 if changed else recovery.get("noProgress", 0) + 1
                    current_recoveries = dict((self.store.get("jobs", job["id"]).get("workerRecovery") or {}))
                    current_recoveries[role] = recovery
                    self.store.update("jobs", job["id"], workerRecovery=current_recoveries)
                    raise workers.WorkerHandoffError(f"{role}: unreadable handoff: {error}") from error
            latest = self.store.get("jobs", job["id"])
            recoveries = dict(latest.get("workerRecovery") or {})
            recoveries.pop(role, None)
            configurations = dict(latest.get("workerConfig") or {})
            if not read_only:
                configurations[role] = {"maxOutputTokens": output_tokens, "model": llm.get("model", ""),
                                        "reason": "successful_handoff", "updatedAt": now()}
                task.log("config/feedback", setting="worker_output_tokens", role=role, selected=output_tokens,
                         reason="successful_handoff")
            self.store.update("jobs", job["id"], runtimeRetries=0, runtimeRetryKey=None, nextRunAt=0,
                              workerRecovery=recoveries, workerConfig=configurations)
            for row in queued:
                self.store.update("messages", row["id"], status="delivered")
            return validated
        except asyncio.CancelledError:
            cancel.set()
            await operation
            raise
        finally:
            self.cli_cancels.pop((job["id"], slot), None)
            for row in queued:
                current_message = self.store.get("messages", row["id"])
                if current_message.get("status") == "delivering":
                    self.store.update("messages", row["id"], status="queued")
            if not self.shutdown and not cancel.is_set():
                for row in self.store.all("messages"):
                    if row.get("jobId") == job["id"] and row.get("role") == role and row.get("status") == "queued":
                        self.store.update("messages", row["id"], status="continuing")
                        self.continue_worker_message(row, job, role)

    def worker_snapshot(self, session_id):
        binding = next((b for b in self.store.all("bindings") if b.get("sessionId") == session_id and b.get("transport") == "cli"), None)
        if not binding:
            return None
        path = ROOT / binding.get("eventsPath", "")
        events = []
        if path.is_file():
            for line in path.read_text(errors="replace").split("\n"):
                with contextlib.suppress(ValueError):
                    events.append(json.loads(line))
        total = len(events)
        snapshot = {**binding, "running": binding.get("status") == "running", "events": events[-400:],
                    "eventsStart": max(0, total - 400), "eventCursor": total,
                    "eventEpoch": binding.get("eventsPath", "")}
        final = binding.get("process", {}).get("finalText")
        if final:
            snapshot["history"] = [{"role": "assistant", "content": final}]
        snapshot["messages"] = [message for message in self.store.all("messages")
                                if message.get("sessionId") == session_id]
        return snapshot

    async def worker_message(self, session_id, text, request_id):
        binding = next((b for b in self.store.all("bindings") if b.get("sessionId") == session_id and b.get("transport") == "cli"), None)
        if not binding:
            raise HarnessError("Unknown CLI worker session")
        job = self.store.get("jobs", binding["jobId"])
        role = binding["role"].split(":", 1)[0]
        process = binding.get("process") or {}
        active = process.get("status") == "running" and process_identity(process.get("pid", 0)) == process.get("processIdentity") and process.get("processIdentity")
        def save():
            self.store.put("messages", {"id": request_id, "sessionId": session_id, "jobId": job["id"],
                "role": role, "text": text, "status": "queued" if active else "continuing", "createdAt": now()})
            self.store.event("worker.message", sessionId=session_id, jobId=job["id"], text=text)
            self.store.event("session.event", sessionId=session_id, jobId=job["id"],
                             data={"type": "user", "text": text})
            return {"accepted": True, "requestId": request_id, "delivery": "next_role_turn" if active else "session_continuation"}
        result = self.store.once(request_id, "worker.message", {"sessionId": session_id, "text": text}, save)
        row = self.store.get("messages", request_id)
        if not active and row.get("status") == "continuing":
            self.continue_worker_message(row, job, role)
        return result

    def continue_worker_message(self, row, job, role):
        request_id, session_id = row["id"], row["sessionId"]
        if any(getattr(turn, "request_id", None) == request_id for turn in self.chat_workers):
            return
        async def continue_session():
            try:
                task = Task.open(job["taskId"])
                await self.run_worker(job, task, role, read_only=True, message=row["text"])
                self.store.update("messages", request_id, status="delivered")
            except asyncio.CancelledError:
                self.store.update("messages", request_id, status="queued")
                raise
            except Exception as error:
                self.store.update("messages", request_id, status="failed", error=str(error))
                self.store.event("worker.error", sessionId=session_id, jobId=job["id"], error=str(error))
        turn = asyncio.create_task(continue_session())
        turn.request_id = request_id
        self.chat_workers.add(turn)
        turn.add_done_callback(self.chat_workers.discard)

    async def worker_cancel(self, session_id):
        binding = next((b for b in self.store.all("bindings") if b.get("sessionId") == session_id and b.get("transport") == "cli"), None)
        if not binding:
            raise HarnessError("Unknown CLI worker session")
        # Cancelling a reply does not cancel a detached experiment.
        for key in (binding["role"], binding["role"].split(":", 1)[0] + ":chat"):
            event = self.cli_cancels.get((binding["jobId"], key))
            if event:
                event.set()
        return {"accepted": True}

    def environment_capacity(self):
        try:
            memory = {line.split(":", 1)[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()}
            cache = Path(load().raw.get("paths", {}).get("uv_cache_dir", "runtime/uv-cache")).expanduser()
            if not cache.is_absolute():
                cache = ROOT / cache
            while not cache.exists():
                cache = cache.parent
            disk = shutil.disk_usage(cache)
            if memory["MemAvailable"] < max(4 * 1024 ** 2, memory["MemTotal"] // 10) or disk.free < 8 * 1024 ** 3:
                return 1
        except (OSError, KeyError, ValueError):
            return 1
        return self.environment_policy["limit"]

    async def install_environment(self, job_id, task, *, recovery=None):
        self.change(job_id, status="queued", activeOperation="environment_wait", reason="Waiting for dependency installation slot")
        async with self.environment_condition:
            self.environment_waiting += 1
            try:
                await self.environment_condition.wait_for(lambda: self.environment_active < self.environment_capacity())
                self.environment_active += 1
            finally:
                self.environment_waiting -= 1
        succeeded = False
        try:
            self.change(job_id, status="running", activeOperation="environment_install", reason="")
            loop = asyncio.get_running_loop()
            cancel = threading.Event()
            self.cli_cancels[job_id, "environment-install"] = cancel
            def persist_process(process):
                future = concurrent.futures.Future()
                def persist():
                    try:
                        self._record_worker_process(job_id, "environment-install", process)
                        future.set_result(None)
                    except BaseException as error:
                        future.set_exception(error)
                loop.call_soon_threadsafe(persist)
                future.result()
            try:
                options = {"recovery": recovery} if recovery else {}
                operation = asyncio.create_task(asyncio.to_thread(pipeline.install_environment, task,
                    cancel=cancel, on_process=persist_process, **options))
                try:
                    result = await asyncio.shield(operation)
                    succeeded = True
                    return result
                except asyncio.CancelledError:
                    cancel.set()
                    await operation
                    raise
            finally:
                self.cli_cancels.pop((job_id, "environment-install"), None)
                if (self.store.get("jobs", job_id) or {}).get("status") in QUEUED_STATES | {"running"}:
                    self.change(job_id, activeOperation=None)
        finally:
            async with self.environment_condition:
                self.environment_active -= 1
                policy = self.environment_policy
                previous_limit = policy["limit"]
                policy["successes"] = policy.get("successes", 0) + 1 if succeeded else 0
                if not succeeded:
                    policy["limit"] = max(1, policy["limit"] // 2)
                elif policy["successes"] >= 2:
                    policy.update(limit=min(self.environment_ceiling, policy["limit"] + 1), successes=0)
                self.store.put("cursors", policy)
                task.log("config/feedback", setting="environment_install_concurrency", previous=previous_limit,
                         selected=policy["limit"], effective=self.environment_capacity(), success=succeeded)
                self.environment_condition.notify_all()

    def stale_infra_recovery(self, job, task, findings):
        """Self-heal jobs trapped in DIAGNOSE by control-plane infra errors already fixed in Harness."""
        if not findings:
            return False
        attempts = int(job.get("infraRecoveryAttempts") or 0)
        if attempts >= 3:
            return False
        chunks = []
        for item in findings:
            if not isinstance(item, dict):
                continue
            chunks.append(str(item.get("message") or ""))
            for ev in item.get("evidence") or []:
                if isinstance(ev, dict):
                    chunks.append(str(ev.get("error") or ev.get("message") or ""))
        blob = "\n".join(chunks)
        if not blob.strip():
            return False
        is_legacy_venv = bool(re.search(r"Method \.venv must not be a symlink outside its configured storage path", blob, re.I))
        is_compaction = bool(re.search(r"MODEL_SWITCH_COMPACTION_FAILED|context compaction failed|cannot switch to [^\n]{0,100}compaction|context[_ -](?:window|length)[_ -]exceeded", blob, re.I))
        is_transport = agent.is_shared_transport_failure(blob) or bool(re.search(r"Environment installation cancelled", blob, re.I))
        cur_vhash = self._verifier_hash()
        prev_gate = job.get("reproduceGate") or {}
        is_stale_gate = (
            prev_gate.get("verifierHash") != cur_vhash
            and bool(re.search(r"Reproduce gate (?:execution failed|rejected)|attempted relative import with no known parent package|KeyError: 'train'|StopIteration", blob, re.I))
        )
        if not (is_legacy_venv or is_compaction or is_transport or is_stale_gate):
            return False
        if is_stale_gate:
            target = "FAST_PROBE"
        else:
            target = "RESEARCH" if is_legacy_venv else (job.get("repairTarget") or "RESEARCH")
            if target not in ("FETCH", "RESEARCH", "IMPLEMENT", "EVALUATE"):
                target = "RESEARCH"
        if is_compaction:
            for role_dir in (task.method_dir / "reproduction" / "agents").glob("*/session.json"):
                with contextlib.suppress(OSError):
                    role_dir.unlink()
        reason = ("Re-running FAST_PROBE under upgraded reproduce-gate verifier" if is_stale_gate
                  else "Re-running RESEARCH with automatic legacy .venv migration" if is_legacy_venv
                  else "Re-running stage with cleared stale worker session" if is_compaction
                  else "Re-running stage after transient transport/installation interruption")
        updates = dict(stage=target, status="queued", authorized=True,
                       diagnosticFindings=[], diagnosticPacket=None, evaluationFailed=False,
                       repairTarget=None, recoveryCircuit=None,
                       infraRecoveryAttempts=attempts + 1, reason=reason)
        if is_stale_gate:
            updates["reproduceGate"] = None
        self.change(job["id"], **updates)
        task.set(phase=Phase(target), status=Status.READY, evaluation_findings=[], diagnostic_packet=None)
        self.store.event("job.stale_infra_recovery", jobId=job["id"], target=target, attempt=attempts + 1, reason=reason)
        return True

    def missing_artifact_recovery(self, job, task, findings):
        """Route missing or stale native metric artifacts to a fresh evaluation."""
        results = job.get("datasetResults") or {}
        candidates = []
        for item in findings:
            key = item.get("result_key")
            if item.get("category") != "audit" or key not in results:
                continue
            for evidence in item.get("evidence") or []:
                error = evidence.get("error", "") if isinstance(evidence, dict) else ""
                if re.search(r"(?:missing file|SHA-256 mismatch): .*Results/Evals/[^;]+/(?:all|avg)\.json(?:;|$)", error, re.I):
                    candidates.append(item)
                    break
        if not candidates or not (task.method_dir / (task.method + ".py")).is_file():
            return False
        attempts = int(job.get("evaluationRecoveryAttempts", 0))
        if attempts >= 2:
            return False
        rejected = {item.get("result_key") for item in candidates if item.get("result_key")}
        retained = {key: value for key, value in (job.get("datasetResults") or {}).items()
                    if key not in rejected}
        self.change(job["id"], stage="EVALUATE", status="queued", authorized=True,
                    evaluation=None, attemptId=None, publicationRecovery=None,
                    diagnosticFindings=[], diagnosticPacket=None, evaluationFailed=False,
                    repairTarget=None, datasetResults=retained,
                    evaluationRecoveryAttempts=attempts + 1, resultsRecovered=True,
                    reason="Recomputing missing or stale native evaluation artifacts")
        task.set(phase=Phase.EVALUATE, status=Status.READY, eval=None,
                 evaluation_findings=[], diagnostic_packet=None)
        self.store.event("job.evaluation_artifact_recovery", jobId=job["id"],
                         attempt=attempts + 1, findings=candidates)
        return True

    def recovery_circuit_open(self, job, task, findings):
        """Persist a recovery key; a repeated unchanged failure cannot spin forever."""
        stable = [{"category": item.get("category"), "message": item.get("message"),
                   "errors": [entry.get("error") for entry in item.get("evidence", []) if entry.get("error")]}
                  for item in findings]
        fingerprint = hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        digest = hashlib.sha256(runner.source_hash(task.method_dir).encode())
        digest.update(self._verifier_hash().encode())
        environment = task.method_dir / "environment"
        if environment.is_dir():
            for path in sorted(environment.rglob("*")):
                if path.is_file() and path.name in {"pyproject.toml", "uv.lock", "requirements.txt"}:
                    digest.update(str(path.relative_to(environment)).encode())
                    digest.update(path.read_bytes())
        key = {"jobId": job["id"], "attempt": job.get("attemptId"),
               "errorFingerprint": fingerprint, "codeHash": digest.hexdigest()}
        previous = job.get("recoveryCircuit") or {}
        if all(previous.get(field) == key[field] for field in ("jobId", "errorFingerprint", "codeHash")):
            reason = "Repeated failure without a code or environment change; recovery blocked"
            self.change(job["id"], status="blocked", authorized=False, reason=reason, failure=findings[0])
            self.store.event("job.recovery_blocked", jobId=job["id"], key=key, findings=findings)
            return True
        self.store.update("jobs", job["id"], recoveryCircuit=key)
        return False

    def route_runtime_failure(self, job_id, task, findings):
        job = self.store.get("jobs", job_id)
        normalized = []
        for finding in findings:
            error = "\n".join(str(evidence.get("error", "")) for evidence in finding.get("evidence") or [])
            category = pipeline.failure_category(error, task.method)
            normalized.append({**finding, "category": category} if category in (
                "environment", "resource", "publication") else finding)
        findings = normalized
        errors = "\n".join(str(evidence.get("error", "")) for finding in findings
                           for evidence in finding.get("evidence") or [])
        if self.fail_fast_on_resource and any(finding["category"] == "resource" for finding in findings):
            evidence = [item for finding in findings for item in finding.get("evidence", [])]
            self.fail_job(job_id, "Evaluation failed due to a resource error", "resource", evidence)
            return True
        if re.search(r"CUDA out of memory|CUDA error: out of memory|torch\.OutOfMemoryError", errors, re.I):
            if load()["budget"].get("pause_on_cuda_oom", False):
                evidence = [item for finding in findings for item in finding.get("evidence", [])]
                reason = "CUDA out of memory with the configured method settings"
                failure = {"category": "oom", "message": reason, "evidence": evidence, "at": now()}
                self.change(job_id, stage="EVALUATE", status="paused", authorized=False,
                            reason=reason, shelvedFailure=failure, repairTarget=None,
                            evaluationTelemetry=None, evaluation=None, resources=[])
                task.set(phase=Phase.EVALUATE, status=Status.READY, eval=None, reason=reason)
                task.log("runtime/oom_paused", **failure)
                return True
            resources = job.get("lastEvaluationResources") or {}
            selected = set(str(resources.get("gpus", "")).split(","))
            devices = [device for device in resources.get("devices", []) if str(device["index"]) in selected or device.get("uuid") in selected]
            total = max((device.get("total_memory_mib") or 0 for device in devices), default=0)
            if total:
                previous = job.get("gpuFeedback") or {}
                retries = previous.get("retries", 0) + 1
                feedback = {"retries": retries, "min_gpu_memory_mib": int(total * 1.25) + 1,
                            "reason": "CUDA out of memory with official method parameters"}
                if retries > 3:
                    self.fail_job(job_id, "GPU memory remains insufficient after three resource changes",
                                  "resource", [item for finding in findings for item in finding.get("evidence", [])],
                                  retries=retries - 1)
                else:
                    self.change(job_id, stage="EVALUATE", status="queued", gpuFeedback=feedback,
                                evaluationFailed=False, repairTarget=None,
                                reason="Selecting a GPU with more available memory after CUDA OOM")
                    task.set(phase=Phase.EVALUATE, status=Status.READY, eval=None)
                task.log("config/feedback", setting="gpu_memory", previous_gpus=resources.get("gpus"), **feedback)
                return True
        for finding in findings:
            for evidence in finding.get("evidence") or []:
                if finding.get("category") != "publication" and not runner.publication_failure({"error": evidence.get("error", "")}):
                    continue
                path = ROOT / evidence.get("file", "")
                try:
                    manifest = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                if not manifest.get("schema") or not manifest.get("dataset"):
                    continue
                key = f"{manifest['schema']}:{manifest['dataset']}:{manifest.get('attempt_id')}"
                previous = job.get("publicationRecovery") or {}
                retries = (previous.get("retries", 0) if previous.get("key") == key else 0) + 1
                recovery = {"key": key, "retries": retries, "dataset": manifest["dataset"],
                            "schema": manifest["schema"], "attemptId": manifest.get("attempt_id")}
                if retries > 5:
                    self.fail_job(job_id, "Harness publication failed repeatedly; computed scores retained",
                                  "publication", finding["evidence"], retries=retries - 1)
                    return True
                self.change(job_id, stage="EVALUATE", status="queued", evaluationFailed=False,
                            publicationRecovery=recovery, nextRunAt=time.time() + min(120, 5 * retries),
                            reason="Recovering publication from existing scores", repairTarget=None)
                task.set(phase=Phase.EVALUATE, status=Status.READY, eval=None)
                task.log("runtime/recovery", category="publication", **recovery)
                return True
        # PyOD CBLOF can reject one degenerate dataset during its clustering
        # split. Preserve the other dataset results and record the boundary
        # failure so the queue can finish without repeatedly refitting it.
        boundary = next((finding for finding in findings if re.search(
            r"Could not form valid cluster separation|change n_clusters", 
            json.dumps(finding, ensure_ascii=False), re.I)), None)
        if boundary and task.method == "CBLOF":
            match = re.search(r"/([^/]+)/manifest\.json", " ".join(
                str(item.get("file", "")) for item in boundary.get("evidence", [])))
            dataset = match.group(1) if match else job.get("pendingDataset")
            results = dict(job.get("datasetResults") or {})
            for key, value in list(results.items()):
                if value.get("dataset") == dataset or key.endswith("/" + str(dataset)):
                    results[key] = {**value, "status": "failed_isolated", "error": boundary.get("message")}
            self.change(job_id, stage="EVALUATE", status="queued", evaluationFailed=False,
                        diagnosticFindings=[boundary], datasetResults=results,
                        reason=f"CBLOF isolated a dataset boundary failure for {dataset}")
            task.set(phase=Phase.EVALUATE, status=Status.READY, evaluation_findings=[boundary])
            task.log("runtime/recovery", category="dataset_boundary", dataset=dataset,
                     action="isolate_failure")
            return True
        environment_errors = [finding for finding in findings if finding.get("category") == "environment"]
        if environment_errors and self.recovery_circuit_open(job, task, environment_errors):
            return True
        if environment_errors and environments.cuda_arch_mismatch(errors):
            # A torch wheel without kernels for this GPU (e.g. cu102 on sm_86) is a
            # deterministic environment defect: repoint the method project at the
            # matching official CUDA wheel line instead of spending repair rounds.
            try:
                result = environments.repair_cuda_wheels(task)
            except environments.CudaWheelRepairError as error:
                task.log("runtime/recovery", category="cuda_wheel", outcome="fallback", error=str(error))
            except (HarnessError, OSError) as error:
                task.log("runtime/recovery", category="cuda_wheel", outcome="failed", error=str(error))
            else:
                previous = job.get("environmentRecovery") or {}
                recovery = {**previous, "mode": "cuda_wheel", "reason": result["source"]["url"],
                            "verifiedImport": True}
                self.change(job_id, stage="EVALUATE", status="queued", evaluationFailed=False,
                            environmentRepairs=0, environmentError=None, environmentRecovery=recovery,
                            repairTarget=None, diagnosticFindings=[],
                            reason="Switched the method environment to official CUDA "
                                   f"{result['build']} wheels for this GPU")
                task.set(phase=Phase.EVALUATE, status=Status.READY, eval=None)
                task.log("runtime/recovery", category="cuda_wheel", outcome="repaired",
                         build=result["build"], smoke=result["smoke"])
                return True
        if environment_errors and job.get("environmentRepairs", 0) < 3:
            error = json.dumps(environment_errors, ensure_ascii=False)
            previous = job.get("environmentRecovery") or {}
            self.change(job_id, stage="RESEARCH", status="queued", environmentError=error,
                        environmentRepairs=job.get("environmentRepairs", 0) + 1, evaluationFailed=False,
                        environmentRecovery=previous, repairTarget=None,
                        reason="Recovering runtime dependencies before continuing the method")
            task.set(phase=Phase.RESEARCH, status=Status.READY, eval=None)
            task.log("runtime/recovery", category="environment", error=error)
            return True
        if environment_errors:
            self.fail_job(job_id, "Runtime dependencies still fail after three environment repairs", "environment",
                          environment_errors[0].get("evidence"), retries=job.get("environmentRepairs", 0))
            return True
        resource_errors = [finding for finding in findings if finding.get("category") == "resource"]
        if resource_errors:
            if job.get("stage") == "DIAGNOSE":
                return False
            if self.recovery_circuit_open(job, task, resource_errors):
                return True
            # Resource and watchdog findings are routed through the diagnoser so
            # an implementer can add cancellation, isolation or heartbeat
            # protection while preserving the official algorithm parameters.
            reason = "Execution resource limit requires a controlled method-local protection"
            self.change(job_id, stage="DIAGNOSE", status="queued", authorized=True,
                        diagnosticFindings=findings, evaluationFailed=True,
                        repairTarget="IMPLEMENT", reason=reason)
            task.set(phase=Phase.DIAGNOSE, status=Status.READY,
                     evaluation_findings=findings, reason=reason)
            task.log("runtime/recovery", category="resource", action="diagnose_protection", findings=resource_errors)
            return True
        return False

    def reconcile_repair_rounds(self, job):
        if job.get("repairCounterVersion") == 2:
            return job
        count = job.get("repairRounds", 0)
        diagnostics = sorted((row for row in self.store.all("diagnostics")
                              if row.get("jobId") == job["id"] and row.get("action") == "repair"),
                             key=lambda row: row.get("createdAt", ""))[:count]
        runtime = []
        if len(diagnostics) == count:
            for row in diagnostics:
                error = "\n".join(str(item.get("error", "")) for item in row.get("evidence") or [])
                category = pipeline.failure_category(error, job["method"])
                if row.get("category") == "environment" or category in ("environment", "resource", "publication") or re.search(
                        r"(?:git clone failed|UV installation failed|Disk quota exceeded|No space left on device|HTTP (?:407|429|5\d\d))", error, re.I):
                    runtime.append(row["id"])
        fields = {"repairCounterVersion": 2}
        if runtime:
            fields.update(repairRounds=max(0, count - len(runtime)),
                          legacyRepairRounds={"count": count, "reclassifiedDiagnostics": runtime, "at": now()})
            self.store.event("job.repair_counter_reconciled", jobId=job["id"], previous=count,
                             selected=fields["repairRounds"], diagnostics=runtime)
        return self.store.update("jobs", job["id"], **fields)

    async def finish_implementation(self, job_id, task):
        check = await self.thread(runner.check_method, task)
        if not check.get("ok"):
            finding = {"category": pipeline.failure_category(check.get("error", ""), task.method),
                       "message": "Method import failed", "evidence": [check]}
            task.set(phase=Phase(advance(State("IMPLEMENT"), "failure").phase), status=Status.READY,
                     implementation_errors=[check], evaluation_findings=[finding])
            self.change(job_id, stage=advance(State("IMPLEMENT"), "failure").phase, diagnosticFindings=[finding], evaluationFailed=True,
                        repairTarget="IMPLEMENT", failure=finding)
            self.route_runtime_failure(job_id, task, [finding])
            return False
        pipeline.snapshot_implementation(task)
        task.set(phase=Phase(advance(State("IMPLEMENT"), "success").phase), status=Status.READY, eval=None)
        job = self.store.get("jobs", job_id)
        if job.get("attemptId"):
            self.store.update("attempts", job["attemptId"], sourceHash=runner.source_hash(task.method_dir), status="evaluating")
        recovery = job.get("environmentRecovery")
        updates = {}
        with contextlib.suppress(HarnessError, OSError, ValueError):
            interface = workers.validate(task, "interface")
            device = (interface.get("compatibility") or {}).get("compute_device")
            if device and job.get("evaluationPlan"):
                plans = [{**plan, "compute_device": device} for plan in job["evaluationPlan"]]
                task.set(evaluation_plan=plans)
                updates["evaluationPlan"] = plans
        self.change(job_id, stage=advance(State("IMPLEMENT"), "success").phase, evaluation=None, diagnosticFindings=[],
                    gpuFeedback=None, environmentError=None,
                    environmentRecovery={**recovery, "verifiedImport": True} if recovery else None, **updates)
        return True

    async def _after_environment_repair(self, job_id, task):
        self.change(job_id, environmentError=None)
        try:
            workers.validate(task, "implementer")
        except (HarnessError, ValueError, OSError):
            task.set(phase=Phase.IMPLEMENT, status=Status.READY)
            self.change(job_id, stage="IMPLEMENT", environmentRecovery=None)
        else:
            await self.finish_implementation(job_id, task)

    async def repair_environment(self, job_id, task):
        job = self.store.get("jobs", job_id)
        previous = job.get("environmentRecovery") or {}
        plan = await self.thread(environments.plan_recovery, task, job.get("environmentError", ""), previous=previous)
        recovery = {**previous, **plan}
        self.change(job_id, environmentRecovery=recovery)
        task.log("runtime/recovery_action", category="environment", **recovery)
        if plan["mode"] == "cuda_wheel":
            try:
                result = await self.thread(environments.repair_cuda_wheels, task)
            except (environments.CudaWheelRepairError, HarnessError, OSError) as error:
                plan = {"mode": "research", "packages": [], "missing_import": None,
                        "reason": f"CUDA wheel repair could not complete: {error}"}
                recovery = {**previous, **plan}
                self.change(job_id, environmentRecovery=recovery)
                task.log("runtime/recovery_action", category="environment", **recovery)
            else:
                recovery = {**recovery, "verifiedImport": True,
                            "reason": f"Official PyTorch {result['build']} wheels verified on this GPU"}
                self.change(job_id, environmentRecovery=recovery)
                task.log("runtime/recovery", category="cuda_wheel", outcome="repaired",
                         build=result["build"], smoke=result["smoke"])
                await self.finish_implementation(job_id, task)
                return
        if plan["mode"] == "research":
            await self.run_worker(self.store.get("jobs", job_id), task, "environment", {"installation_error": job["environmentError"]})
        await self.install_environment(job_id, task, recovery=plan)
        await self._after_environment_repair(job_id, task)

    async def fetch_model_ready(self, job, task):
        started = job.get("fetchModelWaitStartedAt")
        if started is None:
            return True
        async with self.fetch_model_probe_lock:
            stamp, ready, detail = self.fetch_model_probe or (float("-inf"), False, "")
            if time.monotonic() - stamp >= FETCH_MODEL_PROBE_INTERVAL:
                ready, detail = await self.thread(model_transport.probe, load())
                self.fetch_model_probe = (time.monotonic(), ready, detail)
        job_id = job["id"]
        if (self.store.get("jobs", job_id) or {}).get("status") not in QUEUED_STATES | {"running"}:
            return False
        hours = max(0.0, float(load()["budget"].get("fetch_model_wait_hours", 1)))
        checked_at = time.time()
        deadline = started + hours * 3600
        if ready:
            self.change(job_id, fetchModelWaitStartedAt=None)
            task.log("runtime/recovery", category="model_transport", outcome="model_ready", detail=detail)
            return True
        if checked_at >= deadline:
            self.fail_job(job_id, f"FETCH model wait exceeded {hours:g} hours: {detail}",
                          "model_transport", retries=(job.get("runtimeRetryCounts") or {}).get("FETCH:model_transport", 0))
        else:
            reason = f"Waiting for the FETCH model: {detail}"
            task.set(status=Status.READY, reason=reason)
            self.change(job_id, status="queued", reason=reason,
                        nextRunAt=min(checked_at + FETCH_MODEL_PROBE_INTERVAL, deadline))
        return False

    async def work(self, job_id):
        task = None
        try:
            while not self.shutdown:
                job = self.store.get("jobs", job_id)
                if not job or job["status"] in ("done", "failed", "paused", "cancelled", "blocked"):
                    return
                if not job.get("taskId"):
                    self.change(job_id, status="running", reason="")
                    source = job["paper"]
                    value = source.get("input", "")
                    kw = {k: source[k] for k in ("arxiv", "title", "pdf", "url") if source.get(k)}
                    if not kw:
                        kw = {"arxiv": value} if papers.parse_arxiv_id(value) else {"url": value} if value.startswith(("http://", "https://")) else {"pdf": value} if value.lower().endswith(".pdf") else {"title": value}
                    paper = await self.thread(papers.resolve, **kw)
                    task = Task.create(job["method"], paper=paper, code_url=source.get("code"),
                                       env_hint=job.get("environment") or source.get("env"), family=source.get("family"))
                    job = self.change(job_id, taskId=task.id)
                task = Task.open(job["taskId"])
                if job.get("backfillRequested") and not job.get("evaluation"):
                    job = await self.apply_backfill(job, task)
                if not job.get("resultsRecovered") and job.get("legacy"):
                    job = await self.thread(self.recover_results, job, task)
                if job.get("evaluationPlan") and not task.state.get("evaluation_plan"):
                    task.set(evaluation_plan=job["evaluationPlan"])
                stage = job["stage"]
                if stage in ("EVIDENCE", "SMOKE"):
                    stage = normalize_phase(stage)
                    job = self.change(job_id, stage=stage)
                if job.get("until") == stage:
                    self.change(job_id, status="paused", authorized=False, reason="Reached requested phase")
                    return
                if job["status"] != "waiting_gpu":
                    self.change(job_id, status="running", reason="")
                if stage in ("FETCH", "RESEARCH", "IMPLEMENT"):
                    # These stages write only the method and its dedicated UV
                    # project. Migrating a legacy adapter does not modify the
                    # shared environment it previously used.
                    resources = ["method:" + task.method,
                                 "environment:method_" + task.method,
                                 "environment:" + workers.relative(task.method_dir / "environment")]
                    if not self.store.acquire(resources, job_id, mode="write", stage=stage):
                        self.change(job_id, status="queued", reason="Waiting for method/environment writer")
                        return
                    try:
                        if stage == "FETCH":
                            task.set(phase=Phase.FETCH, status=Status.RUNNING)
                            discovery = None
                            with contextlib.suppress(HarnessError, ValueError, OSError):
                                discovery = await self.thread(workers.validate, task, "fetcher")
                            if not discovery:
                                meta = await self.thread(pipeline.fetch_paper, task)
                                supplied = await self.thread(pipeline.use_supplied_source, task, meta)
                                if not supplied:
                                    if not await self.fetch_model_ready(job, task):
                                        return
                                    await self.run_worker(job, task, "fetcher", {"paper_metadata": meta,
                                        "diagnostics": job.get("diagnosticFindings", [])})
                            await self.thread(pipeline.prepare_source, task)
                            # Surface what FETCH established (paper, official repo,
                            # commit) for terminal clients; the pipeline continues.
                            with contextlib.suppress(OSError, ValueError):
                                record = json.loads((task.method_dir / "reproduction/source.json").read_text())
                                paper = record.get("paper") or {}
                                self.change(job_id, sourceDiscovery={
                                    key: value for key, value in {
                                        "repositoryUrl": record.get("repository_url"),
                                        "sourceType": record.get("source_type"),
                                        "library": record.get("library"),
                                        "commit": record.get("commit"),
                                        "supported": record.get("supported"),
                                        "selection": record.get("selection"),
                                        "upstream": record.get("upstream"),
                                        "fileCount": record.get("file_count"),
                                        "evidence": record.get("evidence"),
                                        "reason": record.get("reason") or (record.get("compatibility") or {}).get("reason"),
                                        "paper": {k: paper[k] for k in
                                                  ("title", "url", "pdf_url", "arxiv_id", "authors", "venue", "year")
                                                  if paper.get(k)} or None,
                                    }.items() if value not in (None, "", [], {})})
                            task.set(phase=Phase(advance(State("FETCH"), "success").phase), status=Status.READY)
                            self.change(job_id, stage=advance(State("FETCH"), "success").phase, runtimeRetries=0, runtimeRetryKey=None, nextRunAt=0,
                                        fetchModelWaitStartedAt=None)
                        elif stage == "RESEARCH":
                            if job.get("environmentError"):
                                if environments.cuda_arch_mismatch(job.get("environmentError", "")):
                                    try:
                                        result = await self.thread(environments.repair_cuda_wheels, task)
                                    except (environments.CudaWheelRepairError, HarnessError, OSError) as error:
                                        task.log("runtime/recovery", category="cuda_wheel",
                                                 outcome="fallback", error=str(error))
                                    else:
                                        self.change(job_id, environmentRepairs=0, environmentError=None,
                                                    environmentRecovery={"mode": "cuda_wheel",
                                                        "reason": "Official PyTorch "
                                                                  f"{result['build']} wheels verified "
                                                                  "on this GPU",
                                                        "verifiedImport": True})
                                        task.log("runtime/recovery", category="cuda_wheel",
                                                 outcome="repaired", build=result["build"],
                                                 smoke=result["smoke"])
                                        await self._after_environment_repair(job_id, task)
                                        continue
                                await self.repair_environment(job_id, task)
                                continue
                            # A resumed legacy adapter may already have a
                            # registered, valid environment. Reuse it after an
                            # interrupted implementer turn instead of reopening
                            # the RESEARCH artifact gate.
                            legacy = pipeline.handoff(task).get("legacy_integration")
                            existing_env = (task.method_dir / "environment/pyproject.toml").is_file()
                            registered = runner.method_env(task.method)
                            if legacy and existing_env and registered:
                                task.set(phase=Phase(advance(State("RESEARCH"), "success").phase), status=Status.READY)
                                self.change(job_id, stage=advance(State("RESEARCH"), "success").phase, environment=registered,
                                            reason="Reusing the existing valid method environment after resume")
                                continue
                            task.set(phase=Phase.RESEARCH, status=Status.RUNNING)
                            self.change(job_id, branches={role: {"status": "queued"} for role in
                                                         ("hyperparameters", "interface", "environment")})
                            turns = [asyncio.create_task(self.run_worker(job, task, role, {"diagnostics": job.get("diagnosticFindings", [])})) for role in
                                     ("hyperparameters", "interface", "environment")]
                            try:
                                outcomes = await asyncio.gather(*turns, return_exceptions=True)
                            except BaseException:
                                for turn in turns:
                                    turn.cancel()
                                await asyncio.gather(*turns, return_exceptions=True)
                                raise
                            compatibility = (outcomes[1].get("compatibility") or {}) if isinstance(outcomes[1], dict) else {}
                            if compatibility.get("supported") is False:
                                raise pipeline.UnsupportedPaper(compatibility.get("reason") or "Not compatible with EasyTSAD")
                            for outcome in outcomes:
                                if isinstance(outcome, BaseException):
                                    raise outcome
                            plans = await self.thread(pipeline.evaluation_plan, task)
                            job = self.change(job_id, evaluationPlan=plans)
                            environment = await self.install_environment(job_id, task)
                            task.set(phase=Phase(advance(State("RESEARCH"), "success").phase), status=Status.READY)
                            self.change(job_id, stage=advance(State("RESEARCH"), "success").phase, environment=environment.get("environment"), repairTarget=None,
                                        environmentError=None)
                        else:
                            previous = self.store.get("attempts", job.get("attemptId", ""))
                            attempt_id = previous["id"] if previous and previous.get("status") == "running" else identity("attempt")
                            if not previous or attempt_id != previous["id"]:
                                self.store.put("attempts", {"id": attempt_id, "jobId": job_id,
                                    "number": job.get("repairRounds", 0) + 1, "stage": "IMPLEMENT", "createdAt": now(), "status": "running"})
                            job = self.change(job_id, attemptId=attempt_id)
                            task.set(phase=Phase.IMPLEMENT, status=Status.RUNNING)
                            await self.run_worker(job, task, "implementer", pipeline.handoff(task))
                            await self.install_environment(job_id, task)
                            await self.finish_implementation(job_id, task)
                    finally:
                        await self.release_if_idle(job_id)
                elif stage == "FAST_PROBE":
                    resources = ["method:" + task.method, "environment:method_" + task.method,
                                 "environment:" + workers.relative(task.method_dir / "environment")]
                    if not self.store.acquire(resources, job_id, mode="write", stage=stage):
                        self.change(job_id, status="queued", reason="Waiting for method/environment writer")
                        return
                    try:
                        result = await self.thread(fast_probe.run_fast_probe, task)
                    finally:
                        await self.release_if_idle(job_id)
                    passed = result['status'] == 'PASS'
                    gate_options = job.get('dualGate') or self.default_gate_options(task)
                    if passed and gate_options:
                        fp = self.gate_source_fingerprint(task, gate_options)
                        cached_gate = (self.store.get('jobs', job_id) or {}).get('reproduceGate') or {}
                        if not (cached_gate.get('passed') and cached_gate.get('sourceFingerprint') == fp):
                            outcome = await self.thread(self.run_reproduce_gate, job, task, _source_fingerprint=fp, **gate_options)
                            if not outcome['passed']:
                                continue
                    self.memory_feedback(job_id, 'integration', passed)
                    pending = (self.store.get('jobs', job_id) or {}).get('pendingMemoryRepair')
                    if pending and (not passed or pending.get('trigger') != 'audit_reject'):
                        self.memory_feedback(job_id, 'diagnose', passed)
                        if passed:
                            self.memory_distill(job, task, 'repair_verified',
                                {'diagnosis': pending, 'validation': result}, 'FAST_PROBE',
                                pending.get('fingerprint', ''))
                        self.store.update('jobs', job_id, pendingMemoryRepair=None)
                    action = advance(State("FAST_PROBE"), "success" if result["status"] == "PASS" else "failure")
                    category = {"ENV_FAILURE": "environment", "MISSING_PARAM": "params"}.get(result["status"], "execution")
                    findings = [] if result["status"] == "PASS" else [{"category": category, "message": "Fast probe failed", "evidence": [result]}]
                    task.set(phase=Phase(action.phase), status=Status.READY, fast_probe=result,
                             evaluation_findings=findings, implementation_errors=findings)
                    self.change(job_id, stage=action.phase, diagnosticFindings=findings,
                                evaluationFailed=bool(findings), repairTarget="IMPLEMENT" if findings else None)
                elif stage == "EVALUATE":
                    await self.evaluate(job, task)
                    return
                elif stage == "DIAGNOSE":
                    if self.stale_infra_recovery(job, task, job.get("diagnosticFindings", [])):
                        return
                    if any(item.get("category") == "audit" for item in job.get("diagnosticFindings", [])):
                        audit_findings = await self.thread(pipeline.audit_evaluations, job.get("datasetResults", {}))
                        if self.missing_artifact_recovery(job, task, audit_findings):
                            return
                    if self.route_runtime_failure(job_id, task, job.get("diagnosticFindings", [])):
                        return
                    task.set(phase=Phase.DIAGNOSE, status=Status.RUNNING)
                    findings = job.get("diagnosticFindings", [])
                    packet = job.get("diagnosticPacket") or pipeline.diagnostic_packet(task, findings)
                    diagnosis = await self.run_worker(job, task, "diagnoser", {"findings": findings, "diagnostic_packet": packet})
                    diagnostic = self.diagnose(job_id, diagnosis)
                    if self.route_runtime_failure(job_id, task, [diagnostic]):
                        return
                    budget = min(4, int(load()["budget"]["max_repair_rounds"]))
                    missing_bridge = any(
                        item.get('category') == 'audit_reject' and any(
                            (evidence.get('decision') or {}).get('reason') == 'missing_official_probe'
                            for evidence in item.get('evidence', []) if isinstance(evidence, dict))
                        for item in findings if isinstance(item, dict))
                    action = advance(State("DIAGNOSE", job.get("repairRounds", 0), budget,
                                           bool(job.get("evaluationFailed")), job.get("repairTarget") or
                                           ("IMPLEMENT" if job.get("evaluationFailed") else "EVALUATE")),
                                     "repair" if missing_bridge or diagnostic["action"] == "repair" else "report_only")
                    if action.consume_repair:
                        original_findings = job.get("diagnosticFindings") or [diagnostic]
                        if (not any(item.get("category") == "resource" for item in original_findings)
                                and self.recovery_circuit_open(self.store.get("jobs", job_id), task, original_findings)):
                            return
                        target = action.phase
                        task.set(phase=Phase(target), status=Status.READY, implementation_errors=[diagnostic], eval=None)
                        if job.get("attemptId"):
                            self.store.update("attempts", job["attemptId"], status="repair_required")
                        rejected = {item.get("result_key") for item in original_findings
                                    if item.get("category") == "audit" and item.get("result_key")}
                        retained = ({} if any(item.get('category') == 'audit_reject' for item in original_findings) else
                                    {key: value for key, value in (job.get("datasetResults") or {}).items()
                                     if key not in rejected})
                        self.store.update('jobs', job_id, pendingMemoryRepair={
                            'fingerprint': packet.get('error_fingerprint', ''),
                            'trigger': packet.get('trigger', ''), 'findings': original_findings,
                            'diagnosis': diagnosis})
                        self.change(job_id, stage=target, repairRounds=job.get("repairRounds", 0) + 1,
                                    evaluation=None, status="queued", repairTarget=None, diagnosticPacket=None,
                                    datasetResults=retained)
                    elif action.status == "failed":
                        self.memory_feedback(job_id, 'diagnose', False)
                        reason = ("Repair budget exhausted" if missing_bridge or diagnostic["action"] == "repair"
                                  else "No evidenced repair (report_only)")
                        self.fail_job(job_id, reason, diagnostic["category"], diagnostic.get("evidence"))
                        return
                    else:
                        # Diagnosis concerns the completed dataset. Continue the
                        # configured queue; only evaluate() can establish that
                        # every dataset has finished before entering REPORT.
                        task.set(phase=Phase(action.phase), status=Status.READY)
                        self.change(job_id, stage=action.phase, status="queued")
                elif stage == "REPORT":
                    findings = await self.thread(pipeline.audit_evaluations, job.get("datasetResults", {}))
                    if findings:
                        if self.missing_artifact_recovery(job, task, findings):
                            return
                        action = advance(State("REPORT"), "audit_reject")
                        packet = pipeline.diagnostic_packet(task, findings)
                        self.memory_feedback(job_id, 'integration', False)
                        pending = (self.store.get('jobs', job_id) or {}).get('pendingMemoryRepair')
                        if pending:
                            self.memory_feedback(job_id, 'diagnose', False)
                            self.store.update('jobs', job_id, pendingMemoryRepair=None)
                        self.memory_distill(job, task, 'audit_reject', findings, 'AUDIT', packet['error_fingerprint'])
                        task.set(phase=Phase(action.phase), status=Status.READY, evaluation_findings=findings,
                                 evaluation_failed=True, diagnostic_packet=packet)
                        self.change(job_id, stage=action.phase, diagnosticFindings=findings,
                                    diagnosticPacket=packet, evaluationFailed=True, repairTarget="IMPLEMENT")
                        continue
                    gate_options = self.default_gate_options(task)
                    if gate_options:
                        fp = self.gate_source_fingerprint(task, gate_options)
                        cached_gate = (self.store.get('jobs', job_id) or {}).get('reproduceGate') or {}
                        if not (cached_gate.get('passed') and cached_gate.get('sourceFingerprint') == fp):
                            outcome = await self.thread(self.run_reproduce_gate, job, task, _source_fingerprint=fp, **gate_options)
                            if not outcome['passed']:
                                continue
                    elif load().raw.get('verify', {}).get('enabled', True):
                        self.change(job_id, reproduceGate={'status': 'materials_missing',
                                    'reason': 'official_source_missing'})
                    audit_results = job.get('datasetResults') or {}
                    audit_verified = bool(audit_results) and all(
                        isinstance(result, dict) and result.get('status') == 'success' and result.get('manifest')
                        for result in audit_results.values())
                    pending = (self.store.get('jobs', job_id) or {}).get('pendingMemoryRepair')
                    if pending and audit_verified:
                        self.memory_feedback(job_id, 'diagnose', True)
                        self.memory_distill(job, task, 'repair_verified',
                            {'diagnosis': pending, 'results': job.get('datasetResults', {})},
                            'AUDIT', pending.get('fingerprint', ''))
                        self.store.update('jobs', job_id, pendingMemoryRepair=None)
                    self.memory_feedback(job_id, 'integration', True)
                    task.set(phase=Phase.REPORT, status=Status.RUNNING)
                    benchmark = await self.thread(report.finalize, task)
                    manifest = json.loads(benchmark.read_text())
                    await self.cleanup_completed_runtime(job, task)
                    evidence = {'results': job.get('datasetResults', {}), 'benchmark': workers.relative(benchmark)}
                    for key in ('interface', 'environment', 'environment_evidence'):
                        path = workers.layout(task)[key]
                        if path.is_file():
                            with contextlib.suppress(OSError):
                                evidence[key] = path.read_text()[:8000]
                    if audit_verified:
                        self.memory_distill(job, task, 'audit_pass', evidence, 'AUDIT',
                            hashlib.sha256(json.dumps(evidence, sort_keys=True, default=str).encode()).hexdigest())
                    task.set(phase=Phase(advance(State("REPORT"), "success").phase), status=Status.DONE)
                    self.change(job_id, status="done", stage=advance(State("REPORT"), "success").phase, authorized=False,
                                benchmarkRevision=manifest.get("revision"), evaluationTelemetry=None)
                    if job.get("attemptId"):
                        self.store.update("attempts", job["attemptId"], status="done")
                    return
                elif stage == "DONE":
                    self.change(job_id, status="done", authorized=False)
                    return
                else:
                    raise HarnessError("Unknown job stage " + stage)
        except asyncio.CancelledError:
            pass
        except Exception as error:
            # A worker interrupted during shutdown may surface its cancellation
            # as a normal exception. Recovery owns the persisted job on restart.
            if self.shutdown:
                return
            job = self.store.get("jobs", job_id)
            if not job or job["status"] not in QUEUED_STATES | {"running"}:
                return
            state_lock = isinstance(error, sqlite3.OperationalError) and (
                getattr(error, "sqlite_errorcode", 0) & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                or str(error) in ("database is locked", "database table is locked"))
            evaluation_storage = (job["stage"] == "EVALUATE" and bool(job.get("evaluation"))
                                  and isinstance(error, OSError)
                                  and error.errno in (errno.EIO, errno.ESTALE, errno.ETIMEDOUT))
            if isinstance(error, GuardViolation):
                self.change(job_id, status="blocked", authorized=False, reason=str(error)[:2000])
                self.store.event("job.guard_blocked", jobId=job_id, error=str(error))
                return
            if isinstance(error, environments.EnvironmentNetworkError):
                retry_key = f"{job['stage']}:environment_network"
                counts = dict(job.get("runtimeRetryCounts") or {})
                retries = counts.get(retry_key, 0) + 1
                finding = self.failure_record(job, "environment_network", str(error))
                if retries <= 3:
                    counts[retry_key] = retries
                    retry_at = time.time() + (60, 120, 240)[retries - 1]
                    self.change(job_id, status="queued", nextRunAt=retry_at,
                                runtimeRetryCounts=counts, runtimeRetryKey=retry_key,
                                runtimeRetries=retries, failure=finding, reason=str(error)[:2000])
                    self.store.event("worker.runtime_retry", jobId=job_id, retry=retries,
                                     nextRunAt=retry_at, retryKey=retry_key, error=str(error))
                else:
                    self.fail_job(job_id, "Environment network retries exhausted", "environment_network",
                                  finding["evidence"], retries=retries - 1)
                return
            if isinstance(error, environments.EnvironmentInstallError):
                finding = self.failure_record(job, "environment", str(error))
                self.change(job_id, failure=finding)
                self.route_runtime_failure(job_id, task, [finding])
                return
            if state_lock or evaluation_storage or isinstance(error, (
                    agent.WorkerStartupError, agent.WorkerTransportError, papers.SourceFetchError,
                    workers.WorkerHandoffError, environments.EnvironmentStorageError, report.ReportPublicationError)):
                capacity = isinstance(error, agent.WorkerTransportError) and "no available accounts" in str(error).lower()
                storage = isinstance(error, environments.EnvironmentStorageError)
                kind = ("state_storage_busy" if state_lock
                        else "evaluation_storage" if evaluation_storage
                        else "source_download" if isinstance(error, papers.SourceFetchError)
                        else "environment_storage" if storage
                        else "report_publication" if isinstance(error, report.ReportPublicationError)
                        else "worker_handoff" if isinstance(error, workers.WorkerHandoffError)
                        else "model_output_limit" if isinstance(error, agent.WorkerOutputLimitError)
                        else "model_capacity" if capacity
                        else "worker_startup" if isinstance(error, agent.WorkerStartupError)
                        else "model_transport")
                if kind == "model_transport" and agent.is_shared_transport_failure(error):
                    delay = agent.model_cooldown(failed=True)
                    finding = self.failure_record(job, kind, str(error))
                    self.change(job_id, status="queued", nextRunAt=time.time() + delay,
                                failure=finding, reason=str(error)[:2000])
                    self.store.event("worker.model_cooldown", jobId=job_id, delay=delay, error=str(error))
                    return
                retry_key = f"{job['stage']}:{kind}"
                retry_counts = dict(job.get("runtimeRetryCounts") or {})
                previous = job.get("runtimeRetries", 0) if job.get("runtimeRetryKey") == retry_key else 0
                retries = retry_counts.get(retry_key, previous) + 1
                finding = self.failure_record(job, kind, str(error))
                if evaluation_storage:
                    evidence = finding["evidence"][0]
                    evidence["errno"] = error.errno
                    if error.filename:
                        path = Path(os.fsdecode(error.filename))
                        if path.is_absolute() and not path.is_relative_to(ROOT):
                            evidence["path"] = str(path)
                        else:
                            evidence["file"] = str(path.relative_to(ROOT) if path.is_absolute() else path)
                if retries <= MAX_RUNTIME_RETRIES:
                    retry_counts[retry_key] = retries
                    failed_at = time.time()
                    retry_at = failed_at + min(120, 15 * 2 ** min(retries - 1, 3))
                    recovery = {}
                    if retry_key == "FETCH:model_transport":
                        if self.fetch_model_probe and self.fetch_model_probe[1]:
                            self.fetch_model_probe = None
                        recovery["fetchModelWaitStartedAt"] = failed_at
                    self.change(job_id, status="queued", runtimeRetries=retries, runtimeRetryKey=retry_key, nextRunAt=retry_at,
                                runtimeRetryCounts=retry_counts, failure=finding, reason=str(error)[:2000], **recovery)
                    self.store.event("worker.runtime_retry", jobId=job_id, retry=retries,
                                     nextRunAt=retry_at, retryKey=retry_key, error=str(error))
                    if task is not None:
                        with contextlib.suppress(OSError):
                            task.log("runtime/retry", retry=retries, category=kind, error=str(error))
                    return
                self.fail_job(job_id, str(error), kind, finding["evidence"], retries=retries - 1)
                return
            evidence = self.failure_record(job, "execution", str(error))["evidence"]
            if job.get("taskId"):
                task = Task.open(job["taskId"])
                task.log("scheduler/error", stage=job["stage"], error=str(error))
            if isinstance(error, pipeline.UnsupportedPaper):
                self.fail_job(job_id, str(error), "unsupported", evidence, unsupported=True)
                return
            finding = {"category": "execution", "message": str(error), "action": "report_only", "evidence": evidence}
            self.diagnose(job_id, finding)
            if job.get("evaluation"):
                # An observer failure never authorizes repair alongside a
                # potentially live training process. Keep exact ownership.
                self.change(job_id, status="paused", reason=str(error)[:2000], authorized=False, failure=finding)
            elif job.get("taskId") and job.get("stage") in (
                    "FETCH", "RESEARCH", "IMPLEMENT", "FAST_PROBE", "EVALUATE", "REPORT"):
                action = advance(State(job["stage"]), "failure")
                task.set(phase=Phase(action.phase), status=Status.READY, evaluation_findings=[finding])
                self.change(job_id, stage=action.phase, status="queued", evaluationFailed=True,
                            diagnosticFindings=[finding], failure=finding, repairTarget=job["stage"] if job["stage"] in (
                                "FETCH", "RESEARCH", "REPORT") else "IMPLEMENT")
            else:
                self.fail_job(job_id, str(error), "execution", evidence)
        finally:
            job = self.store.get("jobs", job_id)
            if job and not job.get("evaluation"):
                await self.release_if_idle(job_id)

    async def cleanup_completed_runtime(self, job, task):
        job_id = job["id"]
        resources = ["method:" + task.method, "environment:method_" + task.method,
                     "environment:" + workers.relative(task.method_dir / "environment")]
        if job.get("evaluation") or not self.store.acquire(resources, job_id, mode="write", stage="REPORT"):
            return
        try:
            if await self.thread(environments.dedicated_runtime, task) is None:
                return
            _, _, coverage = await self.thread(self.coverage, task)
            if coverage and all(not row["missing"] for row in coverage):
                removed = await self.thread(environments.discard_runtime, task)
                if removed:
                    task.log("runtime/discarded", path=removed)
        except (HarnessError, OSError, ValueError) as error:
            task.log("runtime/discard_failed", error=str(error))
        finally:
            self.store.release(job_id, resources)

    async def release_if_idle(self, job_id):
        job = self.store.get("jobs", job_id)
        if job and job.get("evaluation"):
            return False
        try:
            for binding in self.store.all("bindings"):
                if binding.get("jobId") == job_id and binding.get("transport") != "cli":
                    state = await self.bridge.call("GET", f"/sessions/{binding['sessionId']}")
                    if self.native_running(state):
                        return False
        except Exception:
            return False  # Unreachable native host is not evidence of quiescence.
        for owner in (job.get("workerProcesses") or {}).values() if job else []:
            if any(worker_alive(process) for process in process_tree(owner)):
                return False
        self.store.release(job_id)
        return True

    def release_completed_gpus(self, job, info, state):
        datasets = info.get("datasets") or []
        gpus = str(info.get("gpus") or "").split(",")
        if (not state.get("running") or len(datasets) < 2 or len(datasets) != len(gpus)
                or len(set(gpus)) != len(gpus) or not all(gpu.isdecimal() or gpu.startswith("GPU-") for gpu in gpus)):
            return
        resources = job.get("resources") or []
        finished = set(state.get("completed_children") or [])
        released = [f"gpu:{gpu}" for dataset, gpu in zip(datasets, gpus)
                    if dataset in finished and f"gpu:{gpu}" in resources]
        if released:
            with self.store.transaction():
                self.change(job["id"], resources=[resource for resource in resources if resource not in released])
                self.store.release(job["id"], released)

    def inspect_evaluation_progress(self, job, task, info, state):
        limit = info.get("progressTimeoutSeconds", 0)
        if limit <= 0 or not info.get("processIdentity"):
            return None
        time_now = time.time()
        run_id = state.get("run_id")
        launch = telemetry.progress_stamp(info.get("started_at"))
        for dataset in info.get("datasets") or state["datasets"]:
            result = state["datasets"].get(dataset, {})
            if result.get("status") not in (None, "running", "pending"):
                continue
            progress = (job.get("progressByDataset") or {}).get(dataset, {})
            if progress.get("runId") != run_id:
                progress = {}
            watch = progress.get("watchdog") or {}
            last = telemetry.progress_stamp(watch.get("lastAdvanceAt"))
            start = last if last is not None else launch
            elapsed = max(0, time_now - start) if start is not None else 0
            anomaly = watch.get("anomaly")
            if not anomaly and elapsed < limit:
                continue
            path = (ROOT / result["run_dir"] / "progress.jsonl" if result.get("run_dir")
                    else task.dir / info["log"])
            message = (f"{dataset}: invalid progress counters" if anomaly else
                       f"{dataset}: no forward progress for {int(elapsed)} seconds")
            return {"category": "progress_anomaly" if anomaly else "progress_stalled",
                    "message": message, "dataset": dataset,
                    "evidence": [{"file": workers.relative(path), "runId": run_id, "lastAdvanceAt":
                                  watch.get("lastAdvanceAt") or info.get("started_at"),
                                  "elapsedWithoutProgressSeconds": int(elapsed), "limitSeconds": limit,
                                  "stage": progress.get("stage"), "curve": progress.get("curve"),
                                  "step": progress.get("step"), "anomaly": anomaly,
                                  "resources": job.get("evaluationTelemetry")}]}
        return None

    async def evaluate(self, job, task):
        job_id = job["id"]
        plans = job.get("evaluationPlan") or pipeline.evaluation_plan(task)
        results = {key: dict(value) for key, value in job.get("datasetResults", {}).items()}
        for plan in plans:
            for dataset in plan["datasets"]:
                key = self.result_key(plan, dataset, plans)
                result = results.get(key)
                if result:
                    config_identity = runner.evaluation_identity(task, plan, dataset)
                    if result.get("configIdentity", config_identity) != config_identity:
                        del results[key]
                    else:
                        result["configIdentity"] = config_identity
        if results != job.get("datasetResults", {}):
            job = self.change(job_id, datasetResults=results)
        pending = [(plan, dataset) for plan in plans for dataset in plan["datasets"]
                   if results.get(self.result_key(plan, dataset, plans), {}).get("status")
                   not in ("success", "failed_isolated")]
        if pending and not job.get("evaluation"):
            recovery = job.get("publicationRecovery") or {}
            attempt = job.get("attemptId")
            for plan, dataset in pending if attempt and not recovery else ():
                run = runner.find_run(task.method, plan["schema"], dataset, attempt_id=attempt)
                if run:
                    with contextlib.suppress(OSError, ValueError):
                        manifest = json.loads((run / "manifest.json").read_text())
                        if runner.publication_failure(manifest):
                            recovery = {"dataset": dataset, "schema": plan["schema"], "attemptId": attempt}
                            job = self.change(job_id, publicationRecovery=recovery)
                            break
            if recovery:
                pending.sort(key=lambda item: (item[0]["schema"], item[1]) != (recovery.get("schema"), recovery.get("dataset")))
        if pending:
            selected_plan, selected_dataset = pending[0]
        else:
            selected_plan, selected_dataset = plans[0], None
        remaining = [dataset for plan, dataset in pending if plan == selected_plan]
        if not pending and not job.get("evaluation"):
            self.change(job_id, stage=advance(State("EVALUATE"), "success").phase, evaluation=None, status="queued")
            return
        if not job.get("evaluation"):
            started = job.get("gpuWaitStartedAt")
            if started is not None and time.time() - started >= float(load()["budget"].get("gpu_wait_hours", 24)) * 3600:
                self.wait_for_gpu(job_id, job.get("reason") or "Waiting for a GPU")
                return
            launch_plan = dict(selected_plan)
            feedback = job.get("gpuFeedback") or {}
            if feedback.get("min_gpu_memory_mib"):
                launch_plan["min_gpu_memory_mib"] = max(int(selected_plan.get("min_gpu_memory_mib", 0)),
                                                        feedback["min_gpu_memory_mib"])
            recovery = job.get("publicationRecovery") or {}
            if (recovery.get("dataset") == remaining[0] and recovery.get("schema") == selected_plan["schema"]
                    and recovery.get("attemptId") == job.get("attemptId")):
                launch_plan["recover_publication"] = True
            training = not launch_plan.get("recover_publication")
            if self.strict_cuda and training and launch_plan.get("compute_device") == "cpu":
                self.change(job_id, status="paused", authorized=False,
                            reason="This method declares CPU execution and this service requires CUDA for model runs")
                return
            if not launch_plan.get("recover_publication"):
                runtime = await self.thread(environments.dedicated_runtime, task)
                if runtime is not None and not (runtime / "bin/python").is_file():
                    resources = ["method:" + task.method, "environment:method_" + task.method,
                                 "environment:" + workers.relative(task.method_dir / "environment")]
                    if not self.store.acquire(resources, job_id, mode="write", stage="EVALUATE"):
                        self.change(job_id, status="queued", reason="Waiting for method/environment writer")
                        return
                    try:
                        await self.install_environment(job_id, task)
                        self.change(job_id, status="queued", reason="")
                    finally:
                        self.store.release(job_id, resources)
                    return
            resource_options = {"strict_cuda": True} if self.strict_cuda else {}
            cpu = launch_plan.get("compute_device") == "cpu" and not self.strict_cuda
            if training:
                launch_plan["async_score_io"] = True
                launch_plan["monitor_gpu"] = not cpu
                peak = 0 if cpu else self.memory_requirement(task.method, launch_plan)
                if peak:
                    launch_plan["min_gpu_memory_mib"] = peak
            else:
                peak = 0
            # Unknown jobs run alone until a real run supplies their memory envelope.
            independent = launch_plan.get("curve_independent") is True
            share = self.gpu_slots > 1 and training and not cpu and peak > 0 and not independent
            gpu_lease = self.gpu_lease_details(launch_plan) if share else {}
            managed_processes = {}
            if share:
                for gpu, leases in self.managed_gpu_leases().items():
                    if len(leases) < self.gpu_slots and all(
                            lease["live"] and lease.get("gpuSlots", 1) > len(leases) for lease in leases):
                        managed_processes[gpu] = len(leases)
                if managed_processes:
                    resource_options["managed_gpu_processes"] = managed_processes
            try:
                discovered = await asyncio.to_thread(runner.evaluation_resources, launch_plan, job.get("gpus"),
                                                      **resource_options)
            except HarnessError as error:
                if self.fail_fast_on_resource and (isinstance(error, GPUSelectionError)
                        or "min_gpu_memory_mib=" in str(error)):
                    self.fail_job(job_id, str(error), "resource")
                else:
                    self.wait_for_gpu(job_id, str(error))
                return
            # The existing launcher can give each dataset its own GPU. Keep a
            # single slot when other papers are ready or this is a score replay.
            available = [g for g in discovered["gpus"].split(",") if g]
            max_datasets = max(1, int(load().raw.get("interactive", {}).get("max_eval_datasets_per_job", 1)))
            other_papers = any(other["id"] != job_id and
                               other["status"] in QUEUED_STATES | {"running"}
                               for other in self.store.all("jobs"))
            if not available or other_papers or not training or share or independent or self.max_active_gpus:
                max_datasets = 1
            selected, selected_resources = [], []
            env_name = runner.method_env(task.method) or task.method
            base_resources = ["method:" + task.method, "environment:" + env_name]
            active_leases = self.managed_gpu_leases() if share or self.max_active_gpus else {}
            devices = {key: device for device in discovered.get("devices", [])
                       for key in (str(device["index"]), device.get("uuid"))}
            launch_options = {}
            curve_workers = 1
            slots = available or ["cpu", *(f"cpu:{index}" for index in range(2, self.cpu_eval_slots + 1))]
            for g in slots:
                if available and self.max_active_gpus and g not in active_leases and len(active_leases) >= self.max_active_gpus:
                    continue
                if available and share:
                    leases = active_leases.get(g, [])
                    device = devices[g]
                    if leases and (len(leases) != managed_processes.get(g) or not device["shareable"]
                                   or any(not lease["live"] or "gpuReservationMiB" not in lease for lease in leases)):
                        continue
                    requested = gpu_lease["gpuReservationMiB"]
                    reserved = sum(lease["gpuReservationMiB"] for lease in leases)
                    used = device["used_memory_mib"]
                    minimum_free = requested + max(0, reserved - used)
                    if device["free_memory_mib"] < minimum_free + discovered.get("gpu_reserve_mib", 0):
                        continue
                candidate = [*selected, g]
                resources = base_resources + ["gpu:" + gpu for gpu in candidate]
                if (not available and independent and not other_papers and training
                        and launch_plan["schema"] in ("naive", "mts")
                        and self.store.acquire(base_resources + ["gpu:" + gpu for gpu in slots],
                                               job_id, mode="read", datasets=remaining[:1])):
                    selected, selected_resources = candidate, base_resources + ["gpu:" + gpu for gpu in slots]
                    curve_workers = self.cpu_eval_slots
                    break
                if self.store.acquire(resources, job_id, mode="read", datasets=remaining[:len(candidate)], **gpu_lease):
                    if available and share:
                        launch_plan["min_gpu_memory_mib"] = minimum_free
                        if leases:
                            launch_options["managed_gpu_processes"] = {g: len(leases)}
                    selected, selected_resources = candidate, resources
                    if len(selected) >= min(max_datasets, len(remaining)):
                        break
            if not selected:
                self.wait_for_gpu(job_id, "Waiting for a resource lease")
                return
            datasets = remaining[:len(selected)]
            resources = selected_resources
            if training and launch_plan["schema"] in ("naive", "mts") and not other_papers:
                if available and independent and not share and peak and len(selected) == 1:
                    # The method holds an exclusive lease during curve parallelism.
                    free = devices[selected[0]]["free_memory_mib"] - discovered.get("gpu_reserve_mib", 0)
                    curve_workers = max(1, min(self.gpu_slots, int(free // peak)))
            if curve_workers > 1:
                launch_plan["curve_workers"] = curve_workers
            gpus = ",".join(selected) if available else "cpu"
            attempt = job.get("attemptId")
            if not attempt and not launch_plan.get("recover_publication"):
                attempt = identity("attempt")
                self.store.put("attempts", {"id": attempt, "jobId": job_id, "stage": "EVALUATE",
                    "createdAt": now(), "status": "evaluating"})
            job = self.change(job_id, status="running", reason="", evaluationLaunching=True, attemptId=attempt,
                              evaluationTelemetry=None, nextRunAt=0,
                              pendingDataset=remaining[0], gpuWaitStartedAt=None, gpuWaitAttemptId=None)
            task.log("config/selection", setting="gpu", selected=gpus, datasets=datasets, resources=discovered, feedback=feedback)
            try:
                snapshot_task = asyncio.create_task(asyncio.to_thread(
                    runner.snapshot_results, task.method, launch_plan['schema'], datasets, attempt))
                try:
                    snapshot = await asyncio.shield(snapshot_task)
                except asyncio.CancelledError:
                    await snapshot_task
                    raise
                if snapshot:
                    job = self.change(job_id, **snapshot)
                    self.store.event('job.result_snapshot', jobId=job_id, **snapshot)
                task.set(evaluation=selected_plan)
                launch = asyncio.create_task(asyncio.to_thread(runner.launch_eval, task, gpus,
                    datasets=datasets, attempt_id=job.get("attemptId"), evaluation=launch_plan, **launch_options))
                interrupted = False
                try:
                    info = await asyncio.shield(launch)
                except asyncio.CancelledError:
                    # Persist the result before propagating cancellation. Pause
                    # can now stop this exact process instead of losing its PID.
                    interrupted = True
                    info = await launch
                info["processIdentity"] = info.get("processIdentity") or process_identity(info["pid"])
                info.update(snapshot)
                if gpu_lease:
                    info["gpuLease"] = gpu_lease
                task.set(phase=Phase.EVALUATE, status=Status.RUNNING, eval=info)
                self.store.update("jobs", job_id, evaluation=info, resources=resources, evaluationLaunching=False)
                if interrupted:
                    raise asyncio.CancelledError()
                job = self.change(job_id, evaluation=info, resources=resources, status="running")
            except BaseException:
                if not (self.store.get("jobs", job_id) or {}).get("evaluation"):
                    self.store.update("jobs", job_id, evaluationLaunching=False)
                    self.store.release(job_id)
                raise
        info = job["evaluation"]
        if task.state.get("eval") != info:
            task.set(eval=info)
        last_heartbeat = 0.0
        interruption = None
        while not self.shutdown:
            current = self.store.get("jobs", job_id)
            if not current or current["status"] not in QUEUED_STATES | {"running"}:
                return
            if info.get("processIdentity") and process_identity(info["pid"]) not in (None, info["processIdentity"]):
                raise HarnessError("Experiment PID was reused; refusing process ownership")
            state = await asyncio.to_thread(lambda: runner.eval_status(task.reload()))
            await self.poll_progress(current, state=state)
            if not state["running"] and info.get("processIdentity") and self.group_alive(info):
                state["running"] = True
            self.release_completed_gpus(current, info, state)
            checked_at = time.monotonic()
            changed = state != current.get("evaluationStatus")
            if changed or checked_at - last_heartbeat >= 30:
                self.record_evaluation_status(job_id, state, changed=changed)
                last_heartbeat = checked_at
            for dataset, value in state.get("datasets", {}).items():
                if value.get("status") == "success":
                    observed_plan = (info.get("evaluation") or selected_plan)
                    results[self.result_key(observed_plan, dataset, plans)] = {**value,
                        "schema": observed_plan["schema"], "dataset_type": observed_plan.get("dataset_type", "UTS"),
                        "configIdentity": runner.evaluation_identity(task, observed_plan, dataset),
                        "dataset": dataset, "run_id": state.get("run_id")}
            if results != (self.store.get("jobs", job_id).get("datasetResults") or {}):
                self.change(job_id, datasetResults=results)
            interruption = (self.store.get("jobs", job_id) or {}).get("progressInterruption") or {}
            owner = [info["pid"], info.get("processIdentity")]
            if interruption.get("owner") != owner:
                interruption = {}
            if not state["running"]:
                break
            if not interruption:
                finding = self.inspect_evaluation_progress(self.store.get("jobs", job_id), task, info, state)
                if finding:
                    interruption = {"owner": owner, "finding": finding}
                    self.change(job_id, progressInterruption=interruption, failure=finding)
                    self.store.event("experiment.progress_interrupted", jobId=job_id, finding=finding)
            if interruption and self.group_alive(info):
                safe_stop(info)
                try:
                    await self.wait_exit(info, timeout=15)
                except HarnessError:
                    if self.group_alive(info):
                        safe_stop(info, signal.SIGKILL)
                    await self.wait_exit(info, timeout=15)
            await asyncio.sleep(2)
        if self.shutdown:
            return
        if not (info.get("evaluation") or {}).get("recover_publication"):
            await asyncio.to_thread(self.record_gpu_peaks, task.method,
                                    info.get("evaluation") or selected_plan, state["datasets"])
        findings = pipeline.evaluation_findings(state)
        if interruption:
            # Preserve independent failures and publication recovery. Signal
            # exits from this group are explained by the recorded interruption.
            if not state.get("done"):
                failures = {d: v for d, v in state["datasets"].items()
                            if v.get("status") in ("success", "failed") or runner.publication_failure(v)}
                findings = [interruption["finding"], *(
                    pipeline.evaluation_findings({**state, "datasets": failures}) if failures else [])]
        complete = all(results.get(self.result_key(plan, dataset, plans), {}).get("status") == "success"
                       for plan in plans for dataset in plan["datasets"])
        next_stage = (advance(State("EVALUATE"), "failure").phase if findings else
                      advance(State("EVALUATE"), "success").phase if complete else "EVALUATE")
        # Results, the completed attempt and lease release are one durable
        # transition. A crash cannot clear ownership before recording success.
        with self.store.transaction():
            self.change(job_id, stage=next_stage, datasetResults=results, evaluation=None,
                        resources=[], evaluationLaunching=False, diagnosticFindings=findings, diagnosticPacket=None, progressInterruption=None,
                        lastEvaluationResources=info.get("resources", {}),
                        evaluationFailed=not state.get("done"), status="queued", readySince=time.time(),
                        repairTarget="IMPLEMENT" if findings else None,
                        failure=next((finding for finding in findings if finding["category"] != "score_anomaly"), None))
            for finding in findings:
                self.diagnose(job_id, {**finding, "action": "report_only"})
            self.store.release(job_id)
        if interruption and interruption["finding"]["category"] == "progress_stalled":
            finding = interruption["finding"]
            self.change(job_id, stage="EVALUATE", repairTarget=None)
            task.set(phase=Phase.EVALUATE, eval=None, evaluation_findings=findings)
            self.fail_job(job_id, finding["message"], finding["category"], finding["evidence"])
            return
        task.set(phase=Phase(next_stage), status=Status.READY, eval=None, evaluation_findings=findings)
        if findings:
            self.route_runtime_failure(job_id, task, findings)
        else:
            self.change(job_id, publicationRecovery=None, gpuFeedback=None, environmentRepairs=0, environmentRecovery=None)

    def publish_metric(self, job, dataset, run_id, data, provisional):
        evaluation = (job.get("evaluation") or {}).get("evaluation") or load()["eval"]
        schema, dtype = evaluation["schema"], evaluation.get("dataset_type", "UTS")
        metric_id = f"{job['id']}:{dtype}:{schema}:{dataset}:{run_id}"
        prior = self.store.get("metrics", metric_id)
        if prior and prior.get("data") == data and prior.get("provisional") == provisional:
            return
        metric = self.store.put("metrics", {"id": metric_id, "jobId": job["id"], "dataset": dataset,
            "schema": schema, "dataset_type": dtype, "runId": run_id, "provisional": provisional, "data": data})
        self.store.event("metric.updated", jobId=job["id"], metric=metric)

    async def poll_progress(self, job, *, state=None):
        if not job.get("taskId"):
            return
        if state is None:
            task = await asyncio.to_thread(Task.open, job["taskId"])
            state = await asyncio.to_thread(runner.eval_status, task)
        run_id = state.get("run_id")
        if not run_id:
            return
        method = job["method"]
        datasets = (job.get("evaluation") or {}).get("datasets") or list(state.get("datasets", {}))
        for dataset in datasets:
            observed = state.get("datasets", {}).get(dataset, {})
            directory = (ROOT / observed["run_dir"] if observed.get("run_dir")
                         else runner.find_run(method, state.get("schema", load()["eval"]["schema"]), dataset,
                                              run_id=run_id, attempt_id=job.get("attemptId")))
            if directory is None:
                continue
            progress_path = directory / "progress.jsonl"
            cursor_id = f"progress:{job['id']}:{job.get('attemptId')}:{dataset}:{run_id}"
            cursor = self.store.get("cursors", cursor_id) or {}
            current_telemetry = cursor.get("telemetryVersion") == telemetry.PROGRESS_VERSION
            offset = int(cursor.get("offset", 0))
            pending = []
            if progress_path.exists():
                if progress_path.stat().st_size < offset:
                    offset = 0
                previous_offset = offset
                with open(progress_path, "rb") as source:
                    source.seek(offset if current_telemetry else 0)
                    while True:
                        start = source.tell()
                        line = source.readline()
                        if not line or not line.endswith(b"\n"):
                            source.seek(start)
                            break
                        try:
                            pending.append((json.loads(line), start < previous_offset))
                        except ValueError:
                            pass
                    offset = source.tell()
                with self.store.transaction():
                    current = self.store.get("jobs", job["id"])
                    by_dataset = dict(current.get("progressByDataset") or {})
                    latest_progress = None
                    for event, replay in pending:
                        if not isinstance(event, dict) or "type" not in event or event.get("run_id", run_id) != run_id:
                            continue
                        payload = event.get("data") or {}
                        previous = by_dataset.get(dataset) or {}
                        prior_step = previous.get("step") or {}
                        intermediate = (event["type"] == "method_progress"
                                        and previous.get("runId") == run_id
                                        and previous.get("curve") == event.get("curve")
                                        and all(prior_step.get(k) == payload.get(k) for k in ("step", "unit", "epoch"))
                                        and not payload.get("invalid_counters")
                                        and not (payload.get("total") is not None and payload.get("completed") == payload.get("total")))
                        if not replay:
                            self.store.event("experiment." + event["type"], jobId=job["id"],
                                             attemptId=job.get("attemptId"), data=event,
                                             coalesce=intermediate)
                        progress = telemetry.advance_progress(previous, event, dataset, run_id)
                        if (job.get("evaluation") or {}).get("progressTimeoutSeconds", 0) > 0:
                            watch = previous.get("watchdog") if previous and previous.get("runId") == run_id else None
                            progress["watchdog"] = telemetry.observe_watchdog(watch, event)
                        if "n_curves_scored" in payload:
                            progress["completed"] = payload["n_curves_scored"]
                        elif "n_curves_evaluated" in payload:
                            progress["completed"] = payload["n_curves_evaluated"]
                        if "total_curves" in payload:
                            progress["total"] = payload["total_curves"]
                        by_dataset[dataset] = progress
                        latest_progress = progress
                        if replay:
                            continue
                        self.store.event("job.progress", jobId=job["id"], progress=progress,
                                         coalesce=intermediate)
                        if event["type"] == "curve_evaluated":
                            self.publish_metric(job, dataset, run_id, {
                                "summary": payload.get("summary", {}),
                                "n_curves_evaluated": payload.get("n_curves_evaluated"),
                                "n_curves_scored": payload.get("n_curves_scored"),
                                "total_curves": payload.get("total_curves"),
                                "diagnostics": payload.get("diagnostics", {})}, True)
                        elif event["type"] == "benchmark_updated":
                            self.store.event("benchmark.updated", jobId=job["id"], data=payload)
                    if latest_progress is not None:
                        self.store.update("jobs", job["id"], progress=latest_progress, progressByDataset=by_dataset)
                    if pending or not current_telemetry:
                        self.store.put("cursors", {"id": cursor_id, "offset": offset, "telemetryVersion": telemetry.PROGRESS_VERSION,
                            "path": workers.relative(progress_path), "jobId": job["id"]})
            manifest_path = directory / "manifest.json"
            if not manifest_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("status") != "success" or not manifest.get("canonical_metrics_committed"):
                continue
            average_path = ROOT / manifest.get("avg_path", "")
            if not average_path.is_file():
                continue
            raw = average_path.read_bytes()
            expected = manifest.get("result_sha256", {}).get(manifest.get("avg_path"))
            if expected and hashlib.sha256(raw).hexdigest() != expected:
                continue
            average = json.loads(raw)
            summary = {}
            for stable, protocol in manifest.get("metric_keys", {}).items():
                value = average.get(protocol, average.get(stable))
                if value is not None:
                    summary[stable] = value if isinstance(value, dict) else {"value": value}
            self.publish_metric(job, dataset, run_id, {"summary": summary,
                "n_curves_evaluated": manifest.get("n_curves_evaluated"),
                "n_curves_scored": manifest.get("n_curves_scored"),
                "total_curves": manifest.get("total_curves"),
                "diagnostics": manifest.get("diagnostics", {})}, False)
        if state.get("running") and (job.get("evaluation") or {}).get("processIdentity"):
            await self.sample_evaluation_resources(job["id"], run_id)

    async def sample_evaluation_resources(self, job_id, run_id):
        async with self.resource_sample_lock:
            if (self.resource_snapshot is None
                    or time.monotonic() - self.resource_snapshot[0] >= telemetry.SAMPLE_INTERVAL):
                self.previous_resource_snapshot = self.resource_snapshot
                self.resource_snapshot = await asyncio.to_thread(telemetry.snapshot)
            job = self.store.get("jobs", job_id)
            info = job.get("evaluation") or {}
            old = job.get("evaluationTelemetry") or {}
            if old.get("runId") == run_id and old.get("sampleMonotonic") == self.resource_snapshot[0]:
                return
            sample = telemetry.summarize(info, run_id, self.resource_snapshot, self.previous_resource_snapshot,
                                         job.get("progressByDataset") or {}, old)
            if sample is not None:
                sample["sampleMonotonic"] = self.resource_snapshot[0]
                with self.store.transaction():
                    self.store.update("jobs", job_id, evaluationTelemetry=sample)
                    self.store.event("job.resources", jobId=job_id, resources=sample)

    async def close(self):
        self.shutdown = True
        if self.loop_task:
            self.loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.loop_task
        # Training processes intentionally survive service restarts; their identities and leases are durable.
        for worker in self.workers.values():
            worker.cancel()
        for turn in self.chat_workers:
            turn.cancel()
        await asyncio.gather(*self.workers.values(), *self.chat_workers, return_exceptions=True)
