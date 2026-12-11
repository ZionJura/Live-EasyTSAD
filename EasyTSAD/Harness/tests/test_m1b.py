import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tsad_harness import domain, fast_probe, workers
from tsad_harness.diagnostic import DiagnosticPacket, SKILLS


def test_dual_loop_and_budget():
    assert [domain.advance(domain.State(p), 'success').phase for p in
            ('IMPLEMENT', 'FAST_PROBE', 'EVALUATE', 'REPORT')] == [
                'FAST_PROBE', 'EVALUATE', 'REPORT', 'DONE']
    for phase in ('IMPLEMENT', 'FAST_PROBE', 'EVALUATE', 'REPORT'):
        assert domain.advance(domain.State(phase), 'failure').phase == 'DIAGNOSE'
    assert domain.advance(domain.State('DIAGNOSE', repairs=3, max_repairs=4), 'repair').consume_repair
    assert domain.advance(domain.State('DIAGNOSE', repairs=4, max_repairs=9, failed=True), 'repair').status == 'failed'
    assert domain.advance(domain.State('AUDIT'), 'audit_reject').phase == 'DIAGNOSE'
    assert domain.normalize_phase(domain.normalize_phase('SMOKE')) == 'EVALUATE'
    assert domain.normalize_phase(domain.normalize_phase('EVIDENCE')) == 'RESEARCH'


@pytest.mark.parametrize('trigger,skill', list(SKILLS.items()))
def test_packet_selects_one_skill(trigger, skill, tmp_path, monkeypatch):
    task = SimpleNamespace(method='Example', dir=tmp_path / 'task', method_dir=tmp_path / 'method', spec={})
    monkeypatch.setattr(workers, 'ROOT', tmp_path)
    monkeypatch.setattr(workers, 'load_skill', lambda path: '<' + path + '>')
    packet = DiagnosticPacket(trigger, 'fingerprint', [], ['method/reproduction/diagnosis.json'])
    text = workers.prompt(task, 'diagnoser', {'diagnostic_packet': packet.as_dict()})
    assert '<' + skill + '/SKILL.md>' in text
    for other in set(SKILLS.values()) - {skill}:
        assert '<' + other + '/SKILL.md>' not in text


def test_real_probe_detects_scores_and_invalid_manifest(tmp_path, monkeypatch):
    import importlib
    original = importlib.import_module
    class Method:
        def __init__(self, params):
            assert params['epochs'] == 1 and params['batch_size'] == 8
        def train_valid_phase(self, data):
            pass
        def test_phase(self, data):
            self.score = data.test[-100:]
        def anomaly_score(self):
            return self.score
    monkeypatch.setattr(importlib, 'import_module', lambda name, *args, **kwargs: SimpleNamespace(Example=Method)
                        if name == 'EasyTSAD.Methods.Example.Example' else original(name, *args, **kwargs))
    config = tmp_path / 'config.toml'
    config.write_text('[Model_Params.Default]\nepochs=9\nbatch_size=100\n')
    result = fast_probe._child('Example', tmp_path)
    assert result['status'] == 'PASS', result
    Method.anomaly_score = lambda self: np.zeros(100)
    assert fast_probe._child('Example', tmp_path)['status'] == 'CODE_ERROR'
    config.write_text('[Model_Params.Default]\nepochs=9\nbatch_size=100\ndate=2026-01-01\n')
    assert fast_probe._child('Example', tmp_path)['status'] == 'CODE_ERROR'


def test_cache_hit_does_not_spawn(tmp_path, monkeypatch):
    task = SimpleNamespace(method='Example', method_dir=tmp_path)
    (tmp_path / 'config.toml').write_text('[Model_Params.Default]\n')
    monkeypatch.setattr(fast_probe.runner, 'method_env', lambda _: 'method_Example')
    monkeypatch.setattr(fast_probe.runner, '_registry', lambda: {'method_Example': {'project': str(tmp_path / 'environment')}})
    monkeypatch.setattr(fast_probe.runner, 'source_hash', lambda _: 'hash')
    monkeypatch.setattr(fast_probe, 'load', lambda: SimpleNamespace(network_env=lambda: {}))
    monkeypatch.setattr(fast_probe, '_interpreter_version', lambda _: 'Python test')
    process = Mock(return_value=Mock(communicate=Mock(return_value=(fast_probe._MARKER + json.dumps({'status': 'PASS'}) + '\n', None))))
    monkeypatch.setattr(fast_probe.subprocess, 'Popen', process)
    assert fast_probe.run_fast_probe(task, cache_dir=tmp_path / 'cache')['cached'] is False
    assert fast_probe.run_fast_probe(task, cache_dir=tmp_path / 'cache')['cached'] is True
    assert process.call_count == 1


def test_mts_probe_in_separate_method_process(tmp_path, monkeypatch):
    import os
    import shlex
    import sys

    method = tmp_path / 'methods' / 'Probe'
    reproduction = method / 'reproduction'
    reproduction.mkdir(parents=True)
    (reproduction / 'adapter.yaml').write_text('compatibility:\n  dataset_types: [MTS]\n')
    (method / '__init__.py').write_text('')
    (method / 'Probe.py').write_text('''
import numpy as np
from EasyTSAD.DataFactory import MTSData
class Probe:
    def __init__(self, params):
        assert params['epochs'] == 1 and params['batch_size'] == 8
        self.mode = params['mode']
        if self.mode == 'missing': raise KeyError('required_param')
    def train_valid_phase(self, data):
        assert isinstance(data, MTSData) and data.train.shape == (256, 2)
    def test_phase(self, data):
        assert isinstance(data, MTSData) and data.test.shape == (256, 2)
        self.values = data.test[:, 0]
    def anomaly_score(self):
        if self.mode == 'zero': return np.zeros(256)
        if self.mode == 'shape': return np.ones((256, 2))
        return self.values
''')
    config = method / 'config.toml'
    def configure(mode, extra=''):
        config.write_text('[Model_Params.Default]\nepochs=5\nbatch_size=64\nmode="' + mode + '"\n' + extra)
    wrapper = tmp_path / 'tsad-fixture'
    wrapper.write_text('#!/bin/sh\nshift 4\nexec ' + shlex.quote(sys.executable) + ' "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setattr(fast_probe.runner, 'TSAD', wrapper)
    monkeypatch.setattr(fast_probe.runner, 'method_env', lambda _: 'fixture')
    monkeypatch.setattr(fast_probe.runner, '_registry', lambda: {'fixture': {'project': str(tmp_path / 'environment')}})
    monkeypatch.setattr(fast_probe, 'load', lambda: SimpleNamespace(network_env=lambda: dict(os.environ)))
    task = SimpleNamespace(method='Probe', method_dir=method)
    cache = tmp_path / 'cache'
    configure('normal')
    result = fast_probe.run_fast_probe(task, cache_dir=cache, timeout=30)
    assert result['status'] == 'PASS', result
    assert result['input_type'] == 'MTS' and result['pid'] != os.getpid()
    cached = fast_probe.run_fast_probe(task, cache_dir=cache, timeout=30)
    assert cached['cached'] and cached['pid'] == result['pid']
    source = method / 'Probe.py'
    source.write_text(source.read_text() + '\n# source revision\n')
    changed = fast_probe.run_fast_probe(task, cache_dir=cache, timeout=30)
    assert changed['status'] == 'PASS' and not changed['cached']
    assert changed['key']['code_hash'] != result['key']['code_hash']
    configure('missing')
    missing = fast_probe.run_fast_probe(task, cache_dir=cache, timeout=30)
    assert missing['status'] == 'MISSING_PARAM' and 'required_param' in missing['error']
    configure('zero')
    zero = fast_probe.run_fast_probe(task, cache_dir=cache, timeout=30)
    assert zero['status'] == 'CODE_ERROR' and 'Degenerate' in zero['error'] and not zero['cached']
    configure('shape')
    shape = fast_probe.run_fast_probe(task, cache_dir=cache, timeout=30)
    assert shape['status'] == 'CODE_ERROR' and '1D' in shape['error']
    configure('normal', 'date=2026-01-01\n')
    invalid = fast_probe.run_fast_probe(task, cache_dir=cache, timeout=30)
    assert invalid['status'] == 'CODE_ERROR' and 'serialization' in invalid['error']


def test_audit_integrity_verdict_distinguishes_pending_recomputation(tmp_path, monkeypatch):
    from tsad_harness import pipeline, verify
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    manifest = tmp_path / 'run' / 'manifest.json'
    manifest.parent.mkdir()
    manifest.write_text('{}')
    results = {'A': {'status': 'success', 'manifest': 'run/manifest.json'}}
    monkeypatch.setattr(verify, 'audit', lambda _: {'status': 'incomplete', 'integrity_status': 'passed', 'issues': ['recomputation pending']})
    assert pipeline.audit_evaluations(results) == []
    monkeypatch.setattr(verify, 'audit', lambda _: {'status': 'failed', 'integrity_status': 'failed', 'issues': ['digest mismatch']})
    findings = pipeline.audit_evaluations(results)
    assert findings[0]['category'] == 'audit' and findings[0]['evidence'][0]['error'] == 'digest mismatch'
