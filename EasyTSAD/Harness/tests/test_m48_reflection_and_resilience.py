import json
import types
import unittest
from pathlib import Path
from unittest import mock

from tsad_harness import agent, memory, reflector, skill_loader
from tsad_harness.scheduler import Scheduler
from tsad_harness.store import Store


class M48ReflectionAndResilienceTest(unittest.TestCase):
    def _tmp_dir(self, name: str) -> Path:
        root = Path(__file__).resolve().parents[3] / "runtime" / "m48-unit-tmp" / name
        root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: __import__("shutil").rmtree(root, ignore_errors=True))
        return root

    def test_shared_transport_matches_connect_timeout(self):
        err = 'diagnoser: error: {"message": "Request timed out.: Connect Timeout Error (attempted address: yyt.s-flag.com:443)"}'
        self.assertTrue(agent.is_shared_transport_failure(err))

    def test_compaction_message_triggers_stale_session_reset(self):
        tmp = self._tmp_dir("compaction")
        session_dir = tmp / "reproduction" / "agents" / "implementer"
        session_dir.mkdir(parents=True)
        session_file = session_dir / "session.json"
        session_file.write_text(json.dumps({"sessionId": "old-sess-1"}))
        task = mock.MagicMock()
        task.method_dir = tmp
        first = agent.RunResult(
            session_id="old-sess-1",
            reason="error",
            error='{"message": "Cannot switch to openai-compatible/gpt-6.1-sol: context compaction failed: upstream"}',
        )
        second = agent.RunResult(session_id="new-sess-2", reason="completed", final_text="ok", reached_model=True)
        cfg = mock.MagicMock()
        cfg.__getitem__.side_effect = lambda k: {"max_wall_minutes_per_run": 5}
        with mock.patch.object(agent, "load", return_value=cfg), \
             mock.patch.object(agent, "_worker_mcp") as mcp_ctx, \
             mock.patch.object(agent, "_run_agent_cli", side_effect=[first, second]) as cli_mock:
            mcp_ctx.return_value.__enter__.return_value = {"url": "http://127.0.0.1:9999/mcp", "pid": 1}
            res = agent._run_agent(task, "hello", label="test", role="implementer", session_id="old-sess-1")
        self.assertTrue(res.ok)
        self.assertEqual(res.session_id, "new-sess-2")
        self.assertFalse(session_file.exists())
        self.assertEqual(cli_mock.call_count, 2)
        self.assertTrue(cli_mock.call_args_list[1].kwargs.get("fresh_session"))

    def test_reflector_clusters_sanitizes_caps_and_hot_loads(self):
        tmp = self._tmp_dir("reflector")
        store = Store(tmp / "state.sqlite3")
        self.addCleanup(store.close)
        for i in range(3):
            memory.record_memory(
                store,
                kind="audit_pitfall",
                paradigm="deep",
                framework="pytorch",
                fingerprint=f"probe-{i}",
                summary_md=f"Missing official_probe.py at /workspace/secret/path/run{i} token sk-1234567890abcdef",
                evidence_ref=f"tasks/M{i}/dual_gate_result.json",
                validation="AUDIT",
                succeeded=False,
            )
            store.put("jobs", {
                "id": f"job-{i}",
                "status": "failed",
                "terminalFailure": {
                    "category": "environment",
                    "message": "ModuleNotFoundError: No module named 'yaml' in /home/user/env",
                    "evidence": [],
                },
            })
        skills_dir = tmp / "skills"
        (skills_dir / "implement").mkdir(parents=True)
        (skills_dir / "implement" / "SKILL.md").write_text("# Base Implement Skill\n")
        archive_dir = tmp / "reflections"
        res = reflector.run_reflection(store, skills_dir=skills_dir, archive_dir=archive_dir, min_cluster=2, max_chars=2000)
        self.assertIn("implementer", res["updatedRoles"])
        self.assertIn("environment", res["updatedRoles"])
        impl_md = (skills_dir / "learned" / "implementer.md").read_text(encoding="utf-8")
        env_md = (skills_dir / "learned" / "environment.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(impl_md), 2000)
        self.assertLessEqual(len(env_md), 2000)
        self.assertNotIn("/workspace/secret", impl_md)
        self.assertNotIn("sk-1234567890abcdef", impl_md)
        self.assertIn("official_probe.py", impl_md)
        self.assertIn("pyyaml", env_md.lower())
        self.assertTrue(list(archive_dir.glob("*.json")))

        with mock.patch.object(skill_loader, "SKILLS_DIR", skills_dir):
            loaded = skill_loader.load_skill("implement/SKILL.md")
        self.assertIn("Learned Lessons (Auto-Reflected)", loaded)
        self.assertIn("official_probe.py", loaded)

    def test_scheduler_auto_reflection_threshold_and_cooldown(self):
        import asyncio
        tmp = self._tmp_dir("sched_reflect")
        store = Store(tmp / "state.sqlite3")
        self.addCleanup(store.close)
        sched = Scheduler(store, bridge=types.SimpleNamespace())

        async def exercise():
            with mock.patch.object(reflector, "run_reflection", return_value={"updatedRoles": ["diagnoser"], "archive": "runtime/reflections/x.json"}) as run_mock:
                for _ in range(4):
                    sched.note_reflection_event()
                await sched.maybe_reflect()
                self.assertEqual(run_mock.call_count, 0)
                sched.note_reflection_event()
                await sched.maybe_reflect()
                if sched.reflection_task is not None:
                    await sched.reflection_task
                self.assertEqual(run_mock.call_count, 1)
                for _ in range(5):
                    sched.note_reflection_event()
                await sched.maybe_reflect()
                self.assertEqual(run_mock.call_count, 1)

        asyncio.run(exercise())



    def test_und_err_socket_is_transport_not_resource(self):
        from tsad_harness import pipeline
        err = 'environment: error: {"message": "terminated: other side closed (UND_ERR_SOCKET)"}'
        self.assertTrue(agent.is_shared_transport_failure(err))
        self.assertEqual(pipeline.failure_category(err, "KMeans"), "transport")
        err2 = 'implementer: error: {"message": "Request timed out.: Connect Timeout Error (attempted address: yyt.s-flag.com:443)"}'
        self.assertEqual(pipeline.failure_category(err2, "KNN"), "transport")

    def test_stale_infra_recovery_unblocks_legacy_venv_and_caps_attempts(self):
        tmp = self._tmp_dir("stale_infra")
        store = Store(tmp / "state.sqlite3")
        self.addCleanup(store.close)
        sched = Scheduler(store, bridge=types.SimpleNamespace())
        job_id = "job-venv-1"
        findings = [{
            "category": "execution",
            "message": "Method .venv must not be a symlink outside its configured storage path",
            "evidence": [{"error": "Method .venv must not be a symlink outside its configured storage path"}],
        }]
        store.put("jobs", {
            "id": job_id, "method": "HBOS", "stage": "DIAGNOSE", "status": "queued",
            "repairTarget": "RESEARCH", "diagnosticFindings": findings,
            "recoveryCircuit": {"jobId": job_id, "errorFingerprint": "abc", "codeHash": "def"},
        })
        task = mock.MagicMock()
        task.method_dir = tmp
        self.assertTrue(sched.stale_infra_recovery(store.get("jobs", job_id), task, findings))
        updated = store.get("jobs", job_id)
        self.assertEqual(updated["stage"], "RESEARCH")
        self.assertEqual(updated["status"], "queued")
        self.assertIsNone(updated["recoveryCircuit"])
        self.assertEqual(updated["infraRecoveryAttempts"], 1)
        # Cap at 3 attempts
        store.update("jobs", job_id, infraRecoveryAttempts=3)
        self.assertFalse(sched.stale_infra_recovery(store.get("jobs", job_id), task, findings))



    def test_evaluation_identity_ignores_infra_execution_flags(self):
        from tsad_harness import runner
        tmp = self._tmp_dir("eval_id")
        task = mock.MagicMock()
        task.method = "Donut"
        task.method_dir = tmp
        base_plan = {"schema": "all_in_one", "dataset_type": "UTS", "datasets": ["NAB"], "seed": 2026}
        launch_plan = {**base_plan, "async_score_io": True, "monitor_gpu": True, "curve_workers": 2, "require_cuda_execution": False}
        self.assertEqual(
            runner.evaluation_identity(task, base_plan, "NAB"),
            runner.evaluation_identity(task, launch_plan, "NAB"),
        )

    def test_alive_handles_vanished_proc_stat_without_crashing(self):
        from tsad_harness import runner
        with mock.patch.object(runner.os, "kill", return_value=None),              mock.patch.object(runner.os, "waitpid", side_effect=ChildProcessError),              mock.patch.object(Path, "read_text", side_effect=FileNotFoundError(2, "No such file")):
            self.assertFalse(runner._alive(999999))


if __name__ == "__main__":
    unittest.main()
