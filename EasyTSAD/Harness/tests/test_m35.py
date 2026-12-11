import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tsad_harness import fast_probe
from tsad_harness.verify_dynamic import verify_dynamic
from tsad_harness.verify_static import verify_static


def test_real_probe_data_and_transient_failure(tmp_path, monkeypatch):
    task = SimpleNamespace(method='Example', method_dir=tmp_path)
    (tmp_path / 'config.toml').write_text('[Model_Params.Default]\nepochs=5\n')
    monkeypatch.setattr(fast_probe.runner, 'method_env', lambda _: 'example')
    monkeypatch.setattr(fast_probe.runner, '_registry', lambda: {'example': {'project': str(tmp_path / 'environment')}})
    monkeypatch.setattr(fast_probe.runner, 'source_hash', lambda _: 'source')
    monkeypatch.setattr(fast_probe, '_interpreter_version', lambda _: 'Python test')
    monkeypatch.setattr(fast_probe, 'load', lambda: SimpleNamespace(network_env=lambda: {}))
    calls = []
    class Process:
        def __init__(self, command, **kwargs):
            calls.append(kwargs['env'])
        def communicate(self, timeout=None):
            status = 'ENV_FAILURE' if len(calls) == 1 else 'PASS'
            return fast_probe._MARKER + json.dumps({'status': status}) + '\n', None
    monkeypatch.setattr(fast_probe.subprocess, 'Popen', Process)
    data = (np.arange(40), np.arange(50))
    assert fast_probe.run_fast_probe(task, cache_dir=tmp_path / 'cache', probe_data=data)['status'] == 'ENV_FAILURE'
    assert not fast_probe.run_fast_probe(task, cache_dir=tmp_path / 'cache', probe_data=data)['cached']
    assert fast_probe.run_fast_probe(task, cache_dir=tmp_path / 'cache', probe_data=data)['cached']
    assert json.loads(calls[-1]['TSAD_PROBE_CONFIG_JSON'])['Model_Params']['Default']['epochs'] == 5
    assert not fast_probe.run_fast_probe(task, cache_dir=tmp_path / 'cache', probe_data=(data[0], data[1] + 1))['cached']


def test_static_filters_metrics_and_follows_called_import(tmp_path):
    official = tmp_path / 'official'
    reproduced = tmp_path / 'reproduced'
    official.mkdir()
    reproduced.mkdir()
    core = 'class Model:\n def loss(self, x): return MSELoss()(x)\n def train(self):\n  optimizer.step()\n'
    (official / 'model.py').write_text(core)
    (official / 'plot_results.py').write_text('class PlotNoise: pass\ndef roc_auc_score(): pass\n')
    (reproduced / 'model.py').write_text(core)
    (reproduced / 'Adapter.py').write_text('from model import Model\nx = Model()\n')
    result = verify_static(official, reproduced / 'Adapter.py')
    assert result['formal_static_score'] == 100
    assert result['delegation_evidence'][0]['symbol'] == 'Model'
    assert 'call:roc_auc_score' not in result['rubric_tree']['loss']['official_features']
    assert 'class:PlotNoise' not in result['rubric_tree']['model_structure']['official_features']


def test_dynamic_separate_interpreters_bridge_and_bound_data(tmp_path):
    official = tmp_path / 'official.py'
    reproduced = tmp_path / 'reproduced.py'
    bridge = tmp_path / 'bridge.py'
    official.write_text('def run(values): return values\n')
    reproduced.write_text('def score(values): return values\n')
    bridge.write_text('def score(module, probe): return module.run(probe["values"])\n')
    result = verify_dynamic(official, reproduced, official_python=sys.executable, reproduced_python=sys.executable,
                            official_adapter_path=bridge, probe_data=(np.arange(40), np.arange(40)))
    assert result['formal_dynamic_score'] == pytest.approx(100)
    binding = result['dynamic_input_binding']
    assert binding['execution_mode'] == 'bound_subprocess'
    for key in ('official_source_sha256', 'reproduced_source_sha256', 'adapter_sha256', 'probe_input_sha256'):
        assert len(binding[key]) == 64


def test_gate_dynamic_exception_preserves_static_and_routes_diagnosis(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from tsad_harness import scheduler, workers
    from tsad_harness.store import Store
    from tsad_harness.verify import run_dual_gate_audit
    official, reproduced = tmp_path / 'official.py', tmp_path / 'method.py'
    source = 'class Model:\n def loss(self): return MSELoss()\n def train(self): optimizer.step()\ndef score(values): raise RuntimeError("broken model")\n'
    official.write_text(source)
    reproduced.write_text(source)
    output = tmp_path / 'gate'
    monkeypatch.setattr(workers, 'ROOT', tmp_path)
    store = Store(tmp_path / 'state.sqlite')
    try:
        job = store.put('jobs', {'id': 'job'})
        task = SimpleNamespace(method='Example', dir=tmp_path/'task', method_dir=tmp_path/'method', spec={}, set=Mock())
        controller = scheduler.Scheduler(store, None)
        controller.change = Mock()
        outcome = controller.run_reproduce_gate(job, task, official_source=official, reproduced_source=reproduced, output_dir=output)
        assert not outcome['passed']
        assert outcome['diagnostic_packet']['trigger'] == 'code_error'
        assert json.loads((output/'verify/static_verification.json').read_text())['score_valid']
        assert controller.change.call_args.kwargs['stage'] == 'DIAGNOSE'
    finally:
        store.close()
