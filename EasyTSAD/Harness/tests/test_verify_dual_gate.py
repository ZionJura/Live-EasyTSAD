import json
from pathlib import Path

import numpy as np
import pytest

from tsad_harness.verify import audit, run_dual_gate_audit
from tsad_harness.verify_dynamic import trace_match, verify_dynamic
from tsad_harness.verify_static import verify_static

SOURCE = '''\nclass Model:\n    def __init__(self):\n        self.layer = Linear()\n    def train(self):\n        optimizer.step()\n    def loss(self, x):\n        return mse_loss(x)\n'''


def source_pair(tmp_path):
    official = tmp_path / 'official.py'
    reproduced = tmp_path / 'method.py'
    official.write_text(SOURCE + '\ndef score(values):\n    return [abs(x) for x in values]\n')
    reproduced.write_text(official.read_text())
    return official, reproduced


def test_static_rubric_and_infra(tmp_path):
    official, reproduced = source_pair(tmp_path)
    assert verify_static(official, reproduced)['formal_static_score'] == 100
    official.write_text(official.read_text() + '\ndef move(x):\n    return x.cuda()\n')
    before = verify_static(official, reproduced)
    patches = tmp_path / 'infra_patches.json'
    patches.write_text(json.dumps({'patches': [{'scope': 'infra', 'semantic_equivalence': True, 'features': ['call:cuda']}]}))
    after = verify_static(official, reproduced, infra_patches=patches)
    assert before['formal_static_score'] < after['formal_static_score'] == 100
    assert after['rubric_tree']['training_flow_and_hyperparameters']['exemptions'] == ['call:cuda']
    reproduced.write_text('class Empty:\n    pass\n')
    assert verify_static(official, reproduced)['formal_static_score'] < 50


def test_traces():
    a = np.sin(np.arange(256) / 7) + np.arange(256) / 256
    assert trace_match(a, a, [50, 100])['score'] == pytest.approx(100)
    assert trace_match(a, np.zeros(256), [50, 100])['score'] == 0
    assert trace_match(a, np.ones(256), [50, 100])['score'] == 0
    assert trace_match(a, -a, [50, 100])['score'] < 80
    assert trace_match(a, a + 10, [50, 100])['score'] < 80
    output = verify_dynamic(lambda p: p['values'], lambda p: p['values'])
    assert output['formal_dynamic_score'] == pytest.approx(100)


def test_end_to_end_and_tamper(tmp_path):
    official, reproduced = source_pair(tmp_path)
    out = tmp_path / 'audit'
    result = run_dual_gate_audit(official, reproduced, out, min_static=90, min_dynamic=90)
    assert result['passed']
    assert audit(out)['passed']
    (out / 'verify/static_verification.json').write_text('{}')
    assert audit(out)['status'] == 'failed'


def test_low_dynamic_rejected(tmp_path):
    official, reproduced = source_pair(tmp_path)
    out = tmp_path / 'audit'
    reproduced.write_text(reproduced.read_text().replace('return [abs(x) for x in values]', 'return [0 for x in values]'))
    result = run_dual_gate_audit(official, reproduced, out)
    assert not result['passed']
    assert audit(out)['status'] == 'failed'


def test_scheduler_rejects_and_records_memory(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tsad_harness import scheduler, workers
    from tsad_harness.store import Store

    monkeypatch.setattr(workers, 'ROOT', tmp_path)
    store = Store(tmp_path / 'state.sqlite')
    try:
        job = store.put('jobs', {'id': 'job'})
        task = SimpleNamespace(method='Example', dir=tmp_path / 'task', method_dir=tmp_path / 'method', spec={}, set=Mock())
        controller = scheduler.Scheduler(store, None)
        controller.change = Mock()
        official, reproduced = source_pair(tmp_path)
        output = tmp_path / 'audit'
        reproduced.write_text(reproduced.read_text().replace('return [abs(x) for x in values]', 'return [0 for x in values]'))
        result = controller.run_reproduce_gate(job, task, official_source=official, reproduced_source=reproduced,
            output_dir=output)
        assert not result['passed']
        change = controller.change.call_args.kwargs
        assert change['stage'] == 'DIAGNOSE'
        assert change['diagnosticPacket']['trigger'] == 'audit_reject'
        assert store.db.execute("SELECT count(*) FROM memories WHERE kind='audit_pitfall'").fetchone()[0] == 1
    finally:
        store.close()


def test_subprocess_probe_uses_both_sources(tmp_path):
    import hashlib
    official, reproduced = source_pair(tmp_path)
    out = tmp_path / 'audit'
    result = run_dual_gate_audit(official, reproduced, out)
    assert result['passed'] and audit(out)['passed']
    report_path = out / 'verify/behavioral_verification.json'
    report = json.loads(report_path.read_text())
    manifest_path = out / 'dual_gate_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert report['execution_mode'] == 'bound_subprocess'
    for role in ('official', 'reproduced'):
        assert report['dynamic_input_binding'][role + '_source_sha256'] == manifest['files'][manifest['dynamic_sources'][role]]
    report['dynamic_input_binding']['official_source_sha256'] = '0' * 64
    report_path.write_text(json.dumps(report))
    manifest['files']['verify/behavioral_verification.json'] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    assert audit(out)['status'] == 'failed'


def test_injected_callbacks_require_test_mode(tmp_path):
    from tsad_harness.verify_formal import audit_dual_gate
    official, reproduced = source_pair(tmp_path)
    out = tmp_path / 'audit'
    callback = lambda p: p['values']
    with pytest.raises(ValueError, match='test-only'):
        run_dual_gate_audit(official, reproduced, out, callback, callback)
    result = run_dual_gate_audit(official, reproduced, out, callback, callback, allow_injected_callbacks=True)
    assert result['passed']
    assert audit(out)['status'] == 'incomplete'
    assert audit_dual_gate(out, allow_injected_callbacks=True)['passed']
