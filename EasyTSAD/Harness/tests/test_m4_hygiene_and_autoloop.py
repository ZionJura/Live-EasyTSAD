import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tsad_harness import config, fast_probe, workers
from tsad_harness.verify_dynamic import verify_dynamic


def test_environment_replaces_ambient_paths():
    env = config.isolated_subprocess_env({'TMPDIR': '/tmp', 'HF_HOME': '/tmp'})
    assert all(Path(env[k]) == config.runtime_tmp_root() for k in ('TMPDIR', 'TEMP', 'TMP'))
    assert all(Path(env[k]).is_relative_to(config.runtime_cache_root()) for k in
               ('XDG_CACHE_HOME', 'HF_HOME', 'TORCH_HOME', 'MPLCONFIGDIR', 'UV_CACHE_DIR'))
    assert env['PYTHONDONTWRITEBYTECODE'] == '1'
    with pytest.raises(ValueError):
        config.isolated_subprocess_env({}, tmp_dir='/tmp')


def test_scratch_cleanup_and_locked_orphan_reclamation():
    with pytest.raises(RuntimeError):
        with config.runtime_scratch('fast-probe') as path:
            assert path.is_relative_to(config.runtime_tmp_root())
            os.utime(path, (time.time() - 100, time.time() - 100))
            config.reclaim_runtime_scratch(1)
            assert path.is_dir()
            raise RuntimeError('failure')
    assert not path.exists()
    with config.runtime_scratch('fast-probe') as orphan:
        pass
    orphan.mkdir()
    (orphan / '.lock').touch()
    os.utime(orphan, (time.time() - 100, time.time() - 100))
    config.reclaim_runtime_scratch(1)
    assert not orphan.exists()


def test_fast_probe_failure_cleans_workdir(tmp_path, monkeypatch):
    task = SimpleNamespace(method='Example', method_dir=tmp_path)
    (tmp_path / 'config.toml').write_text('[Model_Params.Default]\n')
    monkeypatch.setattr(fast_probe.runner, 'method_env', lambda _: 'example')
    monkeypatch.setattr(fast_probe.runner, '_registry', lambda: {})
    monkeypatch.setattr(fast_probe.runner, 'source_hash', lambda _: 'hash')
    monkeypatch.setattr(fast_probe, '_interpreter_version', lambda _: 'test')
    monkeypatch.setattr(fast_probe, 'load', lambda: SimpleNamespace(network_env=lambda: {}))
    calls = []
    def fail(*args, **kwargs):
        calls.append(kwargs)
        assert Path(kwargs['cwd']).name == 'work'
        assert Path(kwargs['cwd']).is_relative_to(config.runtime_tmp_root())
        assert Path(kwargs['env']['TMPDIR']).is_relative_to(config.runtime_tmp_root())
        raise RuntimeError('unexpected')
    monkeypatch.setattr(fast_probe.subprocess, 'Popen', fail)
    with pytest.raises(RuntimeError):
        fast_probe.run_fast_probe(task, cache_dir=tmp_path / 'cache')
    assert not Path(calls[0]['cwd']).exists()


def test_fast_probe_default_cache_is_project_local(tmp_path, monkeypatch):
    task = SimpleNamespace(method='Example', method_dir=tmp_path / 'method')
    task.method_dir.mkdir()
    (task.method_dir / 'config.toml').write_text('[Model_Params.Default]\n')
    cache_root = tmp_path / 'runtime/cache'
    monkeypatch.setattr(fast_probe, 'runtime_cache_root', lambda: cache_root)
    monkeypatch.setattr(fast_probe.runner, 'method_env', lambda _: 'example')
    monkeypatch.setattr(fast_probe.runner, '_registry', lambda: {})
    monkeypatch.setattr(fast_probe.runner, 'source_hash', lambda _: 'hash')
    monkeypatch.setattr(fast_probe, '_interpreter_version', lambda _: 'test')
    monkeypatch.setattr(fast_probe, 'load', lambda: SimpleNamespace(network_env=lambda: {}))
    process = Mock(return_value=Mock(communicate=Mock(return_value=(fast_probe._MARKER + json.dumps({'status': 'PASS'}) + '\n', None))))
    monkeypatch.setattr(fast_probe.subprocess, 'Popen', process)
    assert not fast_probe.run_fast_probe(task)['cached']
    assert fast_probe.run_fast_probe(task)['cached']
    assert len(list((cache_root / 'fast-probe/Example').glob('*.json'))) == 1
    assert not (task.method_dir / 'reproduction/fast-probe-cache').exists()
    assert process.call_count == 1


def test_dynamic_isolated_workdir_and_cleanup(tmp_path):
    source = tmp_path / 'source.py'
    source.write_text('import os\ndef score(values):\n assert os.getcwd().endswith("/work")\n assert os.environ["TMPDIR"].startswith(' + repr(str(config.runtime_tmp_root())) + ')\n open("relative-file", "w").write("isolated")\n return values\n')
    assert verify_dynamic(source, source)['formal_dynamic_score'] == pytest.approx(100)
    assert not (config.ROOT / 'relative-file').exists()
    assert not list((config.runtime_tmp_root() / 'verify-dynamic').glob('tsad-verify-dynamic-*'))
    source.write_text('def score(values): raise RuntimeError("broken")\n')
    with pytest.raises(ValueError, match='broken'):
        verify_dynamic(source, source)
    assert not list((config.runtime_tmp_root() / 'verify-dynamic').glob('tsad-verify-dynamic-*'))


def test_bridge_permissions(monkeypatch, tmp_path):
    monkeypatch.setattr(workers, 'ROOT', tmp_path)
    task = SimpleNamespace(method='Example', method_dir=tmp_path / 'Example')
    bridge = task.method_dir / 'reproduction/official_probe.py'
    assert all(workers.is_write_allowed(task, role, bridge) for role in ('implementer', 'diagnoser'))
    assert not workers.is_write_allowed(task, 'diagnoser', bridge.with_name('other.py'))


def test_shared_catalog_ignored_by_guard_but_denied_to_workers(tmp_path, monkeypatch):
    from tsad_harness import guard
    monkeypatch.setattr(guard, 'ROOT', tmp_path)
    monkeypatch.setattr(workers, 'ROOT', tmp_path)
    catalog = tmp_path / 'EasyTSAD/Methods/catalog.toml'
    catalog.parent.mkdir(parents=True)
    catalog.write_text('new contents')
    task = SimpleNamespace(method='Example', method_dir=catalog.parent / 'Example', dir=tmp_path / 'task')
    baseline = task.dir / 'guard/baseline.json'
    baseline.parent.mkdir(parents=True)
    baseline.write_text(json.dumps({'files': {'EasyTSAD/Methods/catalog.toml': {'size': 1, 'mtime_ns': 1}}}))
    monkeypatch.setattr(guard, 'load_registry', lambda: ({}, None))
    monkeypatch.setattr(guard, 'writable', lambda *args: [])
    monkeypatch.setattr(guard, 'roots', lambda *args, **kwargs: [catalog])
    assert guard.check(task) == []
    assert all(not workers.is_write_allowed(task, role, catalog) for role in workers.ROLE_SKILLS)


def test_snapshot_preserves_only_target_and_retains_three(tmp_path, monkeypatch):
    from tsad_harness import runner
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    method = tmp_path / 'EasyTSAD/Methods/Example'
    method.mkdir(parents=True)
    (method / 'Example.py').write_text('pass')
    for kind in ('Scores', 'Evals'):
        for dataset in ('A', 'B'):
            directory = tmp_path / 'Results' / kind / 'Example/naive' / dataset
            directory.mkdir(parents=True)
            (directory / 'data').write_text(kind + dataset)
    for index in range(4):
        info = runner.snapshot_results('Example', 'naive', ['A'], 'attempt')
        snapshot = tmp_path / info['previousResultSnapshot']
        assert (snapshot / 'Scores/naive/A/data').read_text() == 'ScoresA'
        assert (snapshot / 'Evals/naive/A/data').read_text() == 'EvalsA'
        assert not (snapshot / 'Scores/naive/B').exists()
        assert len(info['code_sha256']) == len(info['artifact_sha256']) == 64
    (tmp_path / 'Results/Scores/Example/naive/A/data').write_text('changed')
    assert (snapshot / 'Scores/naive/A/data').read_text() == 'ScoresA'
    assert (tmp_path / 'Results/Evals/Example/naive/B/data').read_text() == 'EvalsB'
    assert len(list((tmp_path / 'runtime/snapshots/Example').iterdir())) == 3


def test_default_gate_requires_bridge_and_applies_thresholds(tmp_path, monkeypatch):
    from tsad_harness import scheduler
    method = tmp_path / 'method'
    (method / 'upstream').mkdir(parents=True)
    (method / 'reproduction').mkdir()
    (method / 'upstream/Example.py').write_text('def run(values): return values\n')
    (method / 'Example.py').write_text('class Example: pass\n')
    (method / 'config.toml').write_text('[Model_Params.Default]\nepochs=1\n')
    task = SimpleNamespace(method='Example', method_dir=method, dir=tmp_path / 'task')
    monkeypatch.setattr(scheduler, 'load', lambda: SimpleNamespace(raw={'verify': {'min_static': 90., 'min_dynamic': 90.}}))
    monkeypatch.setattr(scheduler.runner, 'method_env', lambda _: None)
    controller = object.__new__(scheduler.Scheduler)
    missing = controller.default_gate_options(task)
    assert missing['missing_official_probe'] is True
    assert 'official_adapter_path' not in missing
    (method / 'reproduction/official_probe.py').write_text('def score(module, probe): return module.run(probe["values"])\n')
    opts = controller.default_gate_options(task)
    assert opts['official_probe'] == Path('Example.py')
    assert opts['min_static'] == opts['min_dynamic'] == 90
    assert opts['reproduced_params'] == {'epochs': 1}


def test_missing_official_probe_runs_static_and_routes_audit_reject(monkeypatch):
    from test_workflow import Fixture
    from tsad_harness import scheduler
    fixture = Fixture()
    fixture.setup_fixture()
    try:
        task, controller = fixture.task, fixture.scheduler
        method = task.method_dir
        (method / 'upstream').mkdir()
        source = 'class Model:\n def train(self): optimizer.step()\n def loss(self, x): return mse_loss(x)\n'
        (method / 'upstream/Example.py').write_text(source)
        (method / 'Example.py').write_text(source)
        (method / 'upstream/model.py').write_text(source)
        (method / 'model.py').write_text(source)
        (method / 'config.toml').write_text('[Model_Params.Default]\n')
        fixture.cfg.raw['verify'] = {'min_static': 90., 'min_dynamic': 90.}
        monkeypatch.setattr(scheduler.runner, 'method_env', lambda _: None)
        job = fixture.job(stage='REPORT')
        options = controller.default_gate_options(task)
        outcome = controller.run_reproduce_gate(job, task, **options)
        assert outcome['reason'] == 'missing_official_probe'
        assert outcome['dynamic'] == 0.0 and not outcome['passed']
        assert json.loads((options['output_dir'] / 'verify/static_verification.json').read_text())['rubric_tree']
        current = fixture.store.get('jobs', 'job')
        assert current['stage'] == 'DIAGNOSE'
        assert current['diagnosticPacket']['trigger'] == 'audit_reject'
        assert 'official_probe.py' in workers.prompt(task, 'diagnoser', {'diagnostic_packet': current['diagnosticPacket']})
    finally:
        fixture.teardown_fixture()


def test_missing_bridge_report_only_diagnosis_still_consumes_repair_budget():
    import asyncio
    from unittest.mock import AsyncMock, patch
    from test_workflow import Fixture
    fixture = Fixture()
    fixture.setup_fixture()
    try:
        task, controller = fixture.task, fixture.scheduler
        finding = {'category': 'audit_reject', 'evidence': [{'decision': {'reason': 'missing_official_probe'}}]}
        fixture.job(stage='DIAGNOSE', evaluationFailed=True, repairTarget='IMPLEMENT', diagnosticFindings=[finding])
        async def worker(*args, **kwargs):
            return {'category': 'execution', 'action': 'report_only', 'evidence': []}
        # Stop immediately after the transition so the test does not run another stage.
        async def finish(*args, **kwargs):
            controller.shutdown = True
        controller.finish_implementation = finish
        async def run_transition():
            with patch.object(controller, 'run_worker', worker), \
                 patch.object(controller, 'recovery_circuit_open', return_value=False), \
                 patch.object(controller, 'install_environment', AsyncMock()):
                await controller.work('job')
        asyncio.run(run_transition())
        job = fixture.store.get('jobs', 'job')
        assert job['repairRounds'] == 1
        assert job['pendingMemoryRepair']['trigger'] == 'audit_reject'
    finally:
        fixture.teardown_fixture()


def test_missing_upstream_is_recorded_without_repair():
    import asyncio
    from unittest.mock import AsyncMock, patch
    from test_workflow import Fixture
    from tsad_harness import pipeline, report
    fixture = Fixture()
    fixture.setup_fixture()
    try:
        task, controller = fixture.task, fixture.scheduler
        fixture.cfg.raw['verify'] = {'enabled': True, 'min_static': 90., 'min_dynamic': 90.}
        fixture.job(stage='REPORT')
        benchmark = task.dir / 'benchmark.json'
        benchmark.write_text('{"revision":"1"}')
        async def run():
            with patch.object(pipeline, 'audit_evaluations', return_value=[]), \
                 patch.object(report, 'finalize', return_value=benchmark), \
                 patch.object(controller, 'cleanup_completed_runtime', AsyncMock()):
                await controller.work('job')
        asyncio.run(run())
        job = fixture.store.get('jobs', 'job')
        assert job['reproduceGate']['status'] == 'materials_missing'
        assert job['repairRounds'] == 0
        assert job['status'] == 'done'
    finally:
        fixture.teardown_fixture()


def test_bundle_exception_cleans_project_local_scratch(monkeypatch):
    from tsad_harness import bundle
    locations = []
    def fail(source, work):
        locations.append(work)
        assert work.is_relative_to(config.runtime_tmp_root() / 'bundle')
        raise RuntimeError('broken bundle')
    monkeypatch.setattr(bundle, '_extract', fail)
    with pytest.raises(RuntimeError, match='broken bundle'):
        bundle.import_bundle(Path('unused'))
    assert not locations[0].exists()


def test_autonomous_loop_rejects_repairs_and_distills(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, patch
    from test_workflow import Fixture
    from tsad_harness import pipeline, report, scheduler, verify

    fixture = Fixture()
    fixture.setup_fixture()
    try:
        controller, task = fixture.scheduler, fixture.task
        method = task.method_dir
        (method / 'upstream').mkdir()
        (method / 'reproduction').mkdir(exist_ok=True)
        (method / 'upstream/Example.py').write_text('def score(values): return values\n')
        (method / 'reproduction/official_probe.py').write_text('def score(module, probe): return module.score(probe["values"])\n')
        (method / 'Example.py').write_text('class Example: pass\n')
        (method / 'config.toml').write_text('[Model_Params.Default]\n')
        fixture.cfg.raw['verify'] = {'min_static': 90., 'min_dynamic': 90.}
        fixture.job(stage='IMPLEMENT')
        events = []
        async def implement(job_id, task):
            events.append('ADAPT')
            controller.change(job_id, stage='FAST_PROBE')
        async def evaluate(job, task):
            events.append('FULL_EVAL')
            controller.change(job['id'], stage='REPORT', status='queued', datasetResults={'A': {'status': 'success', 'manifest': 'ok'}})
        async def worker(job, task, role, context):
            if role == 'diagnoser':
                events.append(context['diagnostic_packet']['trigger'])
                return {'category': 'execution', 'action': 'repair', 'evidence': [{'file': 'methods/Example/Example.py', 'line': 1}]}
            return {}
        def gate(**options):
            events.append('REPRODUCE_GATE')
            assert options['min_static'] == options['min_dynamic'] == 90.
            directory = options['output_dir'] / 'verify'
            directory.mkdir(parents=True)
            (directory / 'static_verification.json').write_text(json.dumps({'rubric_tree': {}}))
            (directory / 'behavioral_verification.json').write_text(json.dumps({'trace_match': {}}))
            return {'passed': events.count('REPRODUCE_GATE') > 1, 'status': 'complete'}
        def probe(task):
            events.append('FAST_PROBE')
            return {'status': 'PASS'}
        benchmark = task.dir / 'benchmark.json'
        benchmark.write_text('{"revision": "1"}')
        async def run():
            with patch.object(controller, 'finish_implementation', implement), patch.object(controller, 'install_environment', AsyncMock()), \
                 patch.object(controller, 'evaluate', evaluate), patch.object(controller, 'run_worker', worker), \
                 patch.object(controller, 'cleanup_completed_runtime', AsyncMock()), \
                 patch.object(controller, 'recovery_circuit_open', return_value=False), \
                 patch.object(scheduler.runner, 'method_env', return_value=None), \
                 patch.object(scheduler.fast_probe, 'run_fast_probe', probe), \
                 patch.object(pipeline, 'audit_evaluations', return_value=[]), \
                 patch.object(report, 'finalize', return_value=benchmark), \
                 patch.object(verify, 'run_dual_gate_audit', gate):
                for _ in range(5):
                    await controller.work('job')
                    if fixture.store.get('jobs', 'job')['status'] == 'done':
                        break
        asyncio.run(run())
        job = fixture.store.get('jobs', 'job')
        assert (job['stage'], job['status'], job['repairRounds']) == ('DONE', 'done', 1)
        assert events == ['ADAPT', 'FAST_PROBE', 'REPRODUCE_GATE', 'audit_reject',
                          'ADAPT', 'FAST_PROBE', 'REPRODUCE_GATE', 'FULL_EVAL']
        kinds = {row[0] for row in fixture.store.db.execute('SELECT kind FROM memories')}
        assert {'audit_pitfall', 'adapter_prototype', 'error_patch'} <= kinds
    finally:
        fixture.teardown_fixture()


def test_uv_proxy_bypass_is_scoped():
    original = {'HTTPS_PROXY': 'http://proxy.example', 'https_proxy': 'http://proxy.example', 'NO_PROXY': 'example.org'}
    actual = config.uv_subprocess_env(original, {'bypass_proxy': True, 'extra_index_url': 'https://download.pytorch.org/whl/cu124'})
    assert 'HTTPS_PROXY' not in actual and 'https_proxy' not in actual
    assert actual['NO_PROXY'] == '*' and actual['UV_EXTRA_INDEX_URL'].endswith('/cu124')
    assert original['HTTPS_PROXY'] == 'http://proxy.example' and original['NO_PROXY'] == 'example.org'


def test_network_failure_cools_without_environment_repair():
    import asyncio
    from unittest.mock import AsyncMock, patch
    from test_workflow import Fixture
    from tsad_harness import environments
    fixture = Fixture()
    fixture.setup_fixture()
    try:
        controller = fixture.scheduler
        fixture.job(stage='IMPLEMENT', environmentRepairs=1, repairRounds=1)
        async def worker(*args, **kwargs):
            return None
        async def failed(*args, **kwargs):
            raise environments.EnvironmentNetworkError('tls handshake eof')
        async def run():
            with patch.object(controller, 'run_worker', worker), patch.object(controller, 'install_environment', failed):
                await controller.work('job')
        asyncio.run(run())
        job = fixture.store.get('jobs', 'job')
        assert job['status'] == 'queued' and job['runtimeRetryKey'] == 'IMPLEMENT:environment_network'
        assert job['nextRunAt'] > time.time() and job['environmentRepairs'] == 1 and job['repairRounds'] == 1
        assert not job.get('recoveryCircuit')
    finally:
        fixture.teardown_fixture()


@pytest.mark.parametrize(('action', 'rounds', 'expected'), [
    ('report_only', 0, 'No evidenced repair (report_only)'),
    ('repair', 4, 'Repair budget exhausted'),
])
def test_diagnosis_terminal_reason(action, rounds, expected):
    import asyncio
    from unittest.mock import patch
    from test_workflow import Fixture
    fixture = Fixture()
    fixture.setup_fixture()
    try:
        controller = fixture.scheduler
        finding = {'category': 'execution', 'message': 'failure', 'evidence': [{'error': 'bad'}]}
        fixture.job(stage='DIAGNOSE', evaluationFailed=True, repairRounds=rounds, diagnosticFindings=[finding])
        (fixture.root / 'failure.log').write_text('bad')
        async def worker(*args, **kwargs):
            return {'category': 'execution', 'action': action, 'evidence': [{'file': 'failure.log', 'error': 'bad'}]}
        async def run():
            with patch.object(controller, 'run_worker', worker), patch.object(controller, 'route_runtime_failure', return_value=False):
                await controller.work('job')
        asyncio.run(run())
        job = fixture.store.get('jobs', 'job')
        assert job['status'] == 'failed' and job['reason'] == expected
    finally:
        fixture.teardown_fixture()


def test_missing_native_artifact_routes_to_evaluate_once():
    from test_workflow import Fixture
    fixture = Fixture(); fixture.setup_fixture()
    try:
        task, controller = fixture.task, fixture.scheduler
        (task.method_dir / 'Example.py').write_text('class Example: pass')
        job = fixture.job(stage='REPORT', datasetResults={'naive:A': {'status':'success','manifest':'old.json'}})
        finding = {'category':'audit','result_key':'naive:A','message':'naive:A: audit incomplete',
                   'evidence':[{'error':'missing file: Results/Evals/Example/naive/A/all.json'}]}
        assert controller.missing_artifact_recovery(job, task, [finding])
        current = fixture.store.get('jobs','job')
        assert current['stage']=='EVALUATE' and current['status']=='queued'
        assert current['evaluationRecoveryAttempts']==1 and current['datasetResults']=={}
        assert not controller.missing_artifact_recovery(current, task, [finding])
        current['evaluationRecoveryAttempts']=2
        assert not controller.missing_artifact_recovery(current, task, [finding])
    finally:
        fixture.teardown_fixture()


def test_stale_hash_routes_to_evaluate_and_stops_at_limit():
    from test_workflow import Fixture
    fixture = Fixture(); fixture.setup_fixture()
    try:
        task, controller = fixture.task, fixture.scheduler
        (task.method_dir / 'Example.py').write_text('class Example: pass')
        finding = {'category':'audit','result_key':'A','evidence':[{'error':'SHA-256 mismatch: Results/Evals/Example/naive/A/all.json'}]}
        original = {'A': {'status':'success','manifest':'old.json'}, 'B': {'status':'success','manifest':'ok.json'}}
        job = fixture.job(stage='REPORT', datasetResults=original)
        assert controller.missing_artifact_recovery(job, task, [finding])
        current = fixture.store.get('jobs','job')
        assert current['datasetResults'] == {'B': original['B']}
        current['datasetResults'] = original
        current['evaluationRecoveryAttempts'] = 2
        assert not controller.missing_artifact_recovery(current, task, [finding])
        bad = {'category':'audit','result_key':'A','evidence':[{'error':'invalid JSON in all.json'}]}
        current['evaluationRecoveryAttempts'] = 0
        assert not controller.missing_artifact_recovery(current, task, [bad])
    finally:
        fixture.teardown_fixture()


def test_leaderboard_catalog_ignored_by_guard_even_in_legacy_baseline_but_denied_to_workers(tmp_path, monkeypatch):
    from tsad_harness import guard
    monkeypatch.setattr(guard, 'ROOT', tmp_path)
    monkeypatch.setattr(workers, 'ROOT', tmp_path)
    catalog = tmp_path / 'LiveLeaderBoard/catalog.toml'
    catalog.parent.mkdir(parents=True)
    catalog.write_text('[methods.FITS]\nname = "FITS"\n')
    task = SimpleNamespace(method='GTA', method_dir=tmp_path / 'EasyTSAD/Methods/GTA', dir=tmp_path / 'task')
    baseline = task.dir / 'guard/baseline.json'
    baseline.parent.mkdir(parents=True)
    baseline.write_text(json.dumps({'files': {'LiveLeaderBoard/catalog.toml': {'size': 1, 'mtime_ns': 1}}}))
    monkeypatch.setattr(guard, 'load_registry', lambda: ({}, None))
    monkeypatch.setattr(guard, 'writable', lambda *args: [])
    monkeypatch.setattr(guard, 'roots', lambda *args, **kwargs: [catalog])
    assert guard.check(task) == []
    assert all(not workers.is_write_allowed(task, role, catalog) for role in workers.ROLE_SKILLS)


def test_discover_resources_caps_reserve_on_idle_exclusive_gpu(monkeypatch):
    from types import SimpleNamespace
    from tsad_harness import phase3, runner
    import pytest

    def fake_run(cmd, **_kwargs):
        if any('--query-compute-apps' in part for part in cmd):
            return SimpleNamespace(stdout='')
        return SimpleNamespace(
            stdout=(
                '0, GPU-small, 12288, 2, 12000, 0\n'
                '1, GPU-busy, 81920, 31920, 50000, 10\n'
                '2, GPU-a800, 81920, 2, 81226, 0\n'
            )
        )

    fake_cfg = SimpleNamespace(gpu_uuids=(), raw={'scheduler': {'gpu_reserve_gb': 8}})
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(runner.subprocess, 'run', fake_run)
    monkeypatch.setattr(phase3, 'nvml_memory', lambda: {})
    monkeypatch.setattr(runner, 'load', lambda: fake_cfg)

    # Peak 77456 + reserve 8192 = 85648 > 81920 total, yet idle A800 (free 81226) can run it.
    res = runner.discover_resources(min_gpu_memory_mib=77456)
    assert res['gpus'] == '2'

    # Genuine OOM feedback above free/total VRAM must still be rejected.
    with pytest.raises(runner.HarnessError, match='min_gpu_memory_mib=110593'):
        runner.discover_resources(min_gpu_memory_mib=102401)


def test_cap_probe_params_and_parallel_verify_dynamic(tmp_path):
    from tsad_harness import verify_dynamic as vd

    orig = {'epochs': 100, 'train_epochs': 50, 'num_epochs': 10, 'lr': 1e-3, 'max_iter': 200, 'flag': True}
    capped = vd.cap_probe_params(orig)
    assert orig['epochs'] == 100  # non-mutating
    assert capped['epochs'] == 2 and capped['train_epochs'] == 2 and capped['num_epochs'] == 2
    assert capped['lr'] == 1e-3 and capped['max_iter'] == 200 and capped['flag'] is True

    off_src = tmp_path / 'official.py'
    rep_src = tmp_path / 'reproduced.py'
    off_bridge = tmp_path / 'official_probe.py'
    rep_bridge = tmp_path / 'reproduced_probe.py'
    stamp_off = tmp_path / 'stamp_off.json'
    stamp_rep = tmp_path / 'stamp_rep.json'
    tmpl = (
        'import json, time\n'
        'def run(vals, epochs):\n'
        '    t0 = time.time()\n'
        '    time.sleep(0.5)\n'
        '    t1 = time.time()\n'
        '    open({stamp!r}, "w").write(json.dumps([t0, t1]))\n'
        '    return [float(x) * epochs for x in vals]\n'
    )
    off_src.write_text(tmpl.format(stamp=str(stamp_off)))
    rep_src.write_text(tmpl.format(stamp=str(stamp_rep)))
    off_bridge.write_text('def score(module, probe):\n    return module.run(probe["values"], probe["params"]["epochs"])\n')
    rep_bridge.write_text('def score(module, probe):\n    return module.run(probe["values"], probe["params"]["epochs"])\n')
    res = vd.verify_dynamic(
        off_src, rep_src,
        official_adapter_path=off_bridge,
        reproduced_adapter_path=rep_bridge,
        reproduced_params={'epochs': 100},
    )
    assert res['formal_dynamic_score'] == 100.0
    assert res['dynamic_input_binding']['probe']['params']['epochs'] == 2
    s0, e0 = json.loads(stamp_off.read_text())
    s1, e1 = json.loads(stamp_rep.read_text())
    assert max(s0, s1) < min(e0, e1), f"branches did not overlap: {(s0, e0)} vs {(s1, e1)}"

def test_gate_source_fingerprint_invalidates_on_change(tmp_path):
    from tsad_harness import scheduler

    off = tmp_path / 'upstream/Demo.py'
    rep = tmp_path / 'Demo.py'
    bridge = tmp_path / 'reproduction/official_probe.py'
    cfg = tmp_path / 'config.toml'
    for path, content in ((off, 'x=1'), (rep, 'y=1'), (bridge, 'def score(m,p): return p["values"]'), (cfg, '[Model_Params.Default]\n')):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    opts = {
        'official_source': tmp_path / 'upstream', 'official_probe': 'Demo.py',
        'reproduced_source': tmp_path, 'reproduced_probe': 'Demo.py',
        'official_adapter_path': bridge, 'config': cfg,
        'min_static': 90.0, 'min_dynamic': 90.0,
    }
    ctrl = scheduler.Scheduler.__new__(scheduler.Scheduler)
    fp1 = ctrl.gate_source_fingerprint(None, opts)
    fp2 = ctrl.gate_source_fingerprint(None, opts)
    assert fp1 == fp2
    rep.write_text('y=2')
    assert ctrl.gate_source_fingerprint(None, opts) != fp1


def test_verify_static_importlib_transitive_and_sibling_scoping(tmp_path):
    from tsad_harness.verify_static import verify_static

    up = tmp_path / 'upstream'
    (up / 'models').mkdir(parents=True)
    (up / 'exp').mkdir(parents=True)
    (up / 'affiliation').mkdir(parents=True)
    (up / 'models/layers.py').write_text('class CustomBlock:\n    def forward(self, x): return Conv1d(x)\n')
    (up / 'models/target.py').write_text(
        'from .layers import CustomBlock\n'
        'class TargetNet:\n'
        '    def __init__(self): self.b = CustomBlock()\n'
    )
    (up / 'models/other_baseline.py').write_text('class UnrelatedBaseline:\n    def f(self): return WeirdLayer()\n')
    (up / 'exp/exp_target.py').write_text(
        'from models.target import TargetNet\n'
        'def train():\n    m = TargetNet()\n    optimizer.step()\n    return mse_loss(m)\n'
    )
    (up / 'exp/exp_other.py').write_text('class OtherExp:\n    def train_other(self): return WeirdOther()\n')
    (up / 'affiliation/metrics.py').write_text('def RangeAUC_volume_opt(): return 1\n')

    rep_dir = tmp_path / 'reproduced'
    rep_dir.mkdir()
    (rep_dir / 'Target.py').write_text(
        'import importlib\n'
        'def load(): return importlib.import_module("upstream.models.target")\n'
        'def train():\n    m = load().TargetNet()\n    optimizer.step()\n    return mse_loss(m)\n'
    )
    res = verify_static(up, rep_dir)
    assert res['score_valid'] is True
    assert res['formal_static_score'] == 100.0
    assert any(d['symbol'] == 'TargetNet' for d in res['delegation_evidence'])
    assert 'class:UnrelatedBaseline' not in res['rubric_tree']['model_structure']['official_features']

    stub_dir = tmp_path / 'stub'
    stub_dir.mkdir()
    (stub_dir / 'FakeTarget.py').write_text('class FakeTarget:\n    def anomaly_score(self): return [0.0]\n')
    fake = verify_static(up, stub_dir)
    assert fake['formal_static_score'] < 20.0


def test_verify_dynamic_relative_import_train_key_and_upstream_dir(tmp_path):
    from tsad_harness.verify import run_dual_gate_audit

    up = tmp_path / 'upstream'
    (up / 'src/utils').mkdir(parents=True)
    (up / 'src/model').mkdir(parents=True)
    (up / 'src/utils/helper.py').write_text('def scale_vec(xs): return [float(x) * 2.0 for x in xs]\n')
    (up / 'src/model/demo.py').write_text(
        'from ..utils.helper import scale_vec\n'
        'class DemoNet:\n'
        '    def train(self): optimizer.step()\n'
        '    def loss(self, x): return mse_loss(x)\n'
        '    def run(self, train, values): return scale_vec(values)\n'
    )
    bridge = tmp_path / 'official_probe.py'
    bridge.write_text(
        'from pathlib import Path\n'
        'def score(module, probe):\n'
        '    root = next(p for p in Path(module.__file__).parents if p.name == "upstream")\n'
        '    assert root.is_dir() and len(probe["train"]) == len(probe["values"])\n'
        '    return module.DemoNet().run(probe["train"], probe["values"])\n'
    )
    rep = tmp_path / 'Demo.py'
    rep.write_text(
        'class DemoNet:\n'
        '    def train(self): optimizer.step()\n'
        '    def loss(self, x): return mse_loss(x)\n'
        'def score(values): return [float(x) * 2.0 for x in values]\n'
    )
    out = tmp_path / 'gate-out'
    res = run_dual_gate_audit(
        up, rep, out,
        official_probe='src/model/demo.py',
        official_adapter_path=bridge,
        min_static=80.0, min_dynamic=90.0,
    )
    assert res['dynamic'] == 100.0
    assert res['passed'] is True


def test_guard_ignores_sibling_method_reproduction_artifacts(tmp_path, monkeypatch):
    from tsad_harness import guard
    monkeypatch.setattr(guard, 'ROOT', tmp_path)
    sibling = tmp_path / 'EasyTSAD/Methods/EncDecAD'
    log_file = sibling / 'reproduction/agents/diagnoser/abc.json'
    code_file = sibling / 'EncDecAD.py'
    log_file.parent.mkdir(parents=True)
    log_file.write_text('{}')
    code_file.write_text('class EncDecAD: pass\n')
    task = SimpleNamespace(method='ALoRa_T', method_dir=tmp_path / 'EasyTSAD/Methods/ALoRa_T', dir=tmp_path / 'task')
    baseline = task.dir / 'guard/baseline.json'
    baseline.parent.mkdir(parents=True)
    baseline.write_text(json.dumps({'files': {
        'EasyTSAD/Methods/EncDecAD/EncDecAD.py': guard._entry(code_file),
    }}))
    monkeypatch.setattr(guard, 'load_registry', lambda: ({}, None))
    monkeypatch.setattr(guard, 'writable', lambda *args: [])
    monkeypatch.setattr(guard, 'roots', lambda *args, **kwargs: [sibling])
    assert guard.check(task) == []
    # Modifying actual sibling code must still be caught!
    code_file.write_text('class EncDecAD: tampered = True\n')
    issues = guard.check(task)
    assert any('EncDecAD.py' in item for item in issues)


def test_stale_infra_recovery_rewinds_old_verifier_gate_failures_to_fast_probe(tmp_path):
    from unittest.mock import Mock
    from tsad_harness import scheduler
    from tsad_harness.store import Store

    store = Store(tmp_path / 'state.sqlite')
    try:
        job = store.put('jobs', {
            'id': 'CANDI', 'stage': 'DIAGNOSE', 'status': 'queued',
            'reproduceGate': {'status': 'failed', 'verifierHash': 'old_hash_000'},
            'recoveryCircuit': {'jobId': 'CANDI', 'errorFingerprint': 'x', 'codeHash': 'old'},
        })
        task = SimpleNamespace(method='CANDI', method_dir=tmp_path / 'CANDI', set=Mock())
        ctrl = scheduler.Scheduler(store, None)
        ctrl.change = Mock()
        findings = [{'category': 'code_error', 'message': 'Reproduce gate execution failed',
                     'evidence': [{'error': 'ImportError: attempted relative import with no known parent package'}]}]
        assert ctrl.stale_infra_recovery(job, task, findings) is True
        kwargs = ctrl.change.call_args.kwargs
        assert kwargs['stage'] == 'FAST_PROBE'
        assert kwargs['recoveryCircuit'] is None
        assert kwargs['reproduceGate'] is None
    finally:
        store.close()
