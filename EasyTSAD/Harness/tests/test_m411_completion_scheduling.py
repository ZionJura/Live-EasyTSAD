"""Tests for M4.11 completion-first scheduling and CPU-only phantom GPU lease reclamation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tsad_harness import runner, scheduler
from tsad_harness.scheduler import Scheduler
from tsad_harness.store import Store


class M411CompletionSchedulingTests(unittest.TestCase):
    def test_finish_line_stages_and_shortest_remaining_evaluate_first(self):
        plan_uts = [{"schema": "naive", "dataset_type": "UTS", "datasets": ["NAB", "TODS", "AIOPS", "WSD"]}]

        def make_eval_job(job_id, done_count, *, status="queued", wait_at=None, ready=100, priority=1, active=False):
            results = {ds: {"status": "success"} for ds in plan_uts[0]["datasets"][:done_count]}
            return {
                "id": job_id,
                "method": job_id,
                "status": status,
                "stage": "EVALUATE",
                "queuePriority": priority,
                "evaluation": {"pid": 123} if active else None,
                "evaluationPlan": plan_uts,
                "datasetResults": results,
                "gpuWaitStartedAt": wait_at,
                "readySince": ready,
            }

        jobs = [
            make_eval_job("FreshWaiter", 0, status="waiting_gpu", wait_at=10, ready=10),
            make_eval_job("MidProgress", 2, status="queued", ready=50),
            make_eval_job("AlmostDone", 3, status="queued", ready=90),
            make_eval_job("P2AlmostDone", 3, status="queued", ready=5, priority=2),
            make_eval_job("LiveRunning", 1, status="running", ready=200, active=True),
            {
                "id": "InReport",
                "method": "InReport",
                "status": "queued",
                "stage": "REPORT",
                "queuePriority": 1,
                "evaluation": None,
                "readySince": 500,
            },
            {
                "id": "InResearch",
                "method": "InResearch",
                "status": "queued",
                "stage": "RESEARCH",
                "queuePriority": 1,
                "evaluation": None,
                "readySince": 1,
            },
        ]

        ordered = [j["id"] for j in sorted(jobs, key=Scheduler.candidate_sort_key)]
        self.assertEqual(
            ordered,
            [
                "LiveRunning",   # active evaluation always observed first
                "InReport",      # P1 finish-line REPORT/AUDIT/PUBLISH beats EVALUATE/RESEARCH
                "AlmostDone",    # P1 EVALUATE with fewest remaining (1) beats mid (2) and fresh (0)
                "MidProgress",   # P1 EVALUATE with 2 remaining beats fresh waiter
                "FreshWaiter",   # P1 EVALUATE fresh 0/4
                "InResearch",    # P1 earlier stage
                "P2AlmostDone",  # P2 stays strictly after P1
            ],
        )

    def test_release_phantom_gpu_lease_for_cpu_only_recovered_eval(self):
        base = Path("/workspace/Live-EasyTSAD-v3/runtime/m411-test")
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            root = Path(tmp)
            method_dir = root / "EasyTSAD/Methods/PureCpuMethod"
            method_dir.mkdir(parents=True)
            (method_dir / "PureCpuMethod.py").write_text("from sklearn.svm import OneClassSVM\nimport numpy as np\n")

            gpu_method_dir = root / "EasyTSAD/Methods/GpuMethod"
            gpu_method_dir.mkdir(parents=True)
            (gpu_method_dir / "GpuMethod.py").write_text("import torch\n")

            store = Store(root / "state.sqlite3")
            sched = Scheduler.__new__(Scheduler)
            sched.store = store

            cpu_job = {"id": "PureCpuMethod", "method": "PureCpuMethod", "evaluationPlan": [{"schema": "naive", "datasets": ["NAB"]}]}
            gpu_job = {"id": "GpuMethod", "method": "GpuMethod", "evaluationPlan": [{"schema": "naive", "datasets": ["NAB"]}]}

            store.acquire(["method:PureCpuMethod", "environment:torch2", "gpu:GPU-777"], "PureCpuMethod", recovered=True, mode="read")
            store.acquire(["method:GpuMethod", "environment:torch2", "gpu:GPU-888"], "GpuMethod", recovered=True, mode="read")

            with mock.patch.object(scheduler, "ROOT", root), mock.patch.object(runner, "gpu_compute_active", return_value=False):
                new_cpu_res = sched.release_phantom_gpu_resources(cpu_job, ["method:PureCpuMethod", "environment:torch2", "gpu:GPU-777"])
                new_gpu_res = sched.release_phantom_gpu_resources(gpu_job, ["method:GpuMethod", "environment:torch2", "gpu:GPU-888"])

            self.assertEqual(new_cpu_res, ["method:PureCpuMethod", "environment:torch2", "gpu:cpu"])
            self.assertEqual(new_gpu_res, ["method:GpuMethod", "environment:torch2", "gpu:GPU-888"])
            leases_after = {(l["owner"], l["resource"]) for l in store.leases()}
            self.assertNotIn(("PureCpuMethod", "gpu:GPU-777"), leases_after)
            self.assertIn(("GpuMethod", "gpu:GPU-888"), leases_after)

            # Fail-closed when GPU actually has an active compute app
            store.acquire(["gpu:GPU-999"], "PureCpuMethod", recovered=True, mode="read")
            with mock.patch.object(scheduler, "ROOT", root), mock.patch.object(runner, "gpu_compute_active", return_value=True):
                kept = sched.release_phantom_gpu_resources(cpu_job, ["method:PureCpuMethod", "gpu:GPU-999"])
            self.assertEqual(kept, ["method:PureCpuMethod", "gpu:GPU-999"])
            store.close()


if __name__ == "__main__":
    unittest.main()
