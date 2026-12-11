import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tsad_harness import memory, scheduler, workers
from tsad_harness.diagnostic import packet_from_findings
from tsad_harness.store import Store


@pytest.fixture
def store(tmp_path):
    db = Store(tmp_path / 'state.sqlite')
    yield db
    db.close()


def put(store, fingerprint='fp', kind='error_patch', **kwargs):
    return memory.record_memory(store, kind=kind, fingerprint=fingerprint, paradigm='unsupervised',
        framework='torch', summary_md='fix missing parameter', evidence_ref='run/manifest.json',
        validation='FAST_PROBE', **kwargs)


def test_schema_upsert_and_validation(store):
    one = put(store)
    two = put(store)
    assert one['id'] == two['id'] and two['success_count'] == 1
    assert store.db.execute('select count(*) from memories').fetchone()[0] == 1
    with pytest.raises(ValueError):
        put(store, succeeded=False)
    with pytest.raises(ValueError):
        memory.record_memory(store, kind='adapter_prototype', fingerprint='f', summary_md='x', evidence_ref='y')


def test_retrieval_ranking_and_retirement(store):
    exact = put(store, 'exact')
    popular = put(store, 'other')
    put(store, 'unrelated', kind='env_recipe')
    memory.record_outcome(store, [popular['id']], True)
    got = memory.retrieve_memories(store, 'diagnose', paradigm='unsupervised', framework='torch', fingerprint='exact')
    assert [x['id'] for x in got] == [exact['id'], popular['id']]
    assert not memory.retrieve_memories(store, 'diagnose', paradigm='supervised')
    memory.record_outcome(store, [exact['id']], False)
    assert memory.retrieve_memories(store, 'diagnose')[0]['id'] == popular['id']
    memory.record_outcome(store, [exact['id']], False)
    memory.record_outcome(store, [exact['id']], False)
    assert exact['id'] not in [x['id'] for x in memory.retrieve_memories(store, 'diagnose', fingerprint='exact')]
    memory.record_outcome(store, [exact['id']], True)
    assert memory.retrieve_memories(store, 'diagnose', fingerprint='exact')[0]['id'] == exact['id']


def test_distillation_triggers_and_callback(store):
    cb = Mock(return_value={'adapter_prototype': {'summary_md': 'validated adapter', 'tags': ['torch']}})
    base = dict(paradigm='unsupervised', framework='torch', evidence_ref='evidence.json', evidence={'result': 'pass'})
    made = memory.distill_experience(store, trigger='audit_pass', validation='AUDIT', llm=cb, **base)
    assert {x['kind'] for x in made} == {'adapter_prototype', 'env_recipe'}
    assert made[0]['summary_md'] == 'validated adapter'
    assert 'distiller' in cb.call_args.args[0].lower()
    assert memory.distill_experience(store, trigger='repair_verified', validation='FAST_PROBE', **base)[0]['kind'] == 'error_patch'
    assert memory.distill_experience(store, trigger='audit_reject', validation='AUDIT', **base)[0]['kind'] == 'audit_pitfall'
    with pytest.raises(ValueError):
        memory.distill_experience(store, trigger='repair_verified', validation=None, **base)


def test_diagnostic_packet_injection_and_audit_feedback(store, tmp_path, monkeypatch):
    monkeypatch.setattr(workers, 'ROOT', tmp_path)
    task = SimpleNamespace(method='Example', dir=tmp_path / 'task', method_dir=tmp_path / 'method',
                           spec={'paradigm': 'unsupervised', 'framework': 'torch'})
    findings = [{'category': 'audit', 'message': 'invalid manifest'}]
    packet = packet_from_findings(findings, ['method/reproduction/diagnosis.json']).as_dict()
    memory.distill_experience(store, trigger='audit_reject', validation='AUDIT',
        paradigm='unsupervised', framework='torch', fingerprint=packet['error_fingerprint'],
        evidence_ref='task', evidence=findings)
    job = store.put('jobs', {'id': 'job'})
    controller = scheduler.Scheduler(store, None)
    context = controller.memory_inject(job, task, 'diagnoser', {'diagnostic_packet': packet})
    assert context['diagnostic_packet']['retrieved_memories'][0]['kind'] == 'audit_pitfall'
    prompt = workers.prompt(task, 'diagnoser', context)
    assert 'audit_pitfall' in prompt and 'invalid manifest' in prompt
    controller.memory_feedback('job', 'diagnose', False)
    assert memory.retrieve_memories(store, 'diagnose')[0]['fail_count'] == 1


def test_scheduler_audit_rejection_flows_into_diagnostic_memory():
    from unittest.mock import AsyncMock, patch
    from test_workflow import Fixture
    from tsad_harness import pipeline

    fixture = Fixture()
    fixture.setup_fixture()
    try:
        finding = {'category': 'audit', 'result_key': 'A', 'message': 'bad digest',
                   'evidence': [{'error': 'bad digest'}]}
        fixture.job(stage='REPORT', until='IMPLEMENT', datasetResults={'A': {'status': 'success'}})
        (fixture.task.method_dir / 'Example.py').write_text('broken = True\n')
        diagnosis = {'category': 'execution', 'action': 'repair',
                     'evidence': [{'file': 'methods/Example/Example.py', 'line': 1}]}
        seen = []
        async def diagnose(job, task, role, context):
            seen.append(fixture.scheduler.memory_inject(job, task, role, context))
            return diagnosis
        with patch.object(pipeline, 'audit_evaluations', return_value=[finding]), \
             patch.object(fixture.scheduler, 'run_worker', AsyncMock(side_effect=diagnose)):
            asyncio.run(fixture.scheduler.work('job'))
        assert seen[0]['diagnostic_packet']['retrieved_memories'][0]['kind'] == 'audit_pitfall'
        assert fixture.store.get('jobs', 'job')['pendingMemoryRepair']['trigger'] == 'audit_reject'
    finally:
        fixture.teardown_fixture()
