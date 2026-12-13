import json
import pytest
from types import SimpleNamespace
from unittest.mock import patch

from tsad_harness import agent, skill_loader, scheduler


def test_learned_skill_hot_reload_and_bound(monkeypatch, tmp_path):
    monkeypatch.setattr(skill_loader, 'SKILLS_DIR', tmp_path)
    base = tmp_path / 'implement' / 'SKILL.md'
    base.parent.mkdir()
    base.write_text('Base $name')
    learned = tmp_path / 'learned' / 'implementer.md'
    learned.parent.mkdir()
    learned.write_text('x' * 2500)
    result = skill_loader.load_skill('implement/SKILL.md', {'name': 'Ada'})
    assert result.endswith('x' * 2000)
    learned.write_text('New $literal')
    assert skill_loader.load_skill('implement/SKILL.md', {'name': 'Ada'}).endswith('New $literal')
from tsad_harness.store import Store


def test_skill_cache_and_structured_context(tmp_path, monkeypatch):
    monkeypatch.setattr(skill_loader, 'SKILLS_DIR', tmp_path)
    p = tmp_path / 'x.md'
    p.write_text('Hello $name: $context')
    assert '"value": 1' in skill_loader.load_skill('x.md', {'name': 'Ada', 'context': {'value': 1}})
    p.write_text('Changed $name')
    assert skill_loader.load_skill('x.md', {'name': 'Ada'}) == 'Changed Ada'


def test_skills_do_not_discourage_fidelity_audit():
    text = '\n'.join(p.read_text().lower() for p in skill_loader.SKILLS_DIR.rglob('*.md'))
    assert 'do not audit scientific fidelity' not in text
    assert 'no source-hash comparison' not in text
    assert 'no source fidelity or hash gate' not in text


def test_progress_coalescing_preserves_cursor_and_other_events(tmp_path):
    store = Store(tmp_path / 'state.sqlite3')
    for i in range(500):
        store.event('job.progress', jobId='a', progress=i, coalesce=True)
        store.event('experiment.method_progress', jobId='a', data=i, coalesce=True)
    cursor = store.cursor()
    store.event('job.progress', jobId='a', progress='stage change')
    store.event('job.error', jobId='a', error='bad')
    store.event('job.progress', jobId='a', progress=501, coalesce=True)
    events = store.events(limit=1000)
    assert len(events) == 4
    assert [e['type'] for e in store.events(after=cursor)] == ['job.progress', 'job.error', 'job.progress']
    assert events[-1]['progress'] == 501
    store.close()


def test_recovery_circuit_detects_unchanged_and_allows_changed_code(tmp_path):
    store = Store(tmp_path / 'state.sqlite3')
    job = store.put('jobs', {'id': 'j', 'attemptId': 'a', 'status': 'queued'})
    controller = object.__new__(scheduler.Scheduler)
    controller.store = store
    task = SimpleNamespace(method_dir=tmp_path)
    finding = [{'category': 'resource', 'message': 'stalled', 'evidence': [{'error': 'same'}]}]
    with patch.object(scheduler.runner, 'source_hash', return_value='v1'):
        assert not controller.recovery_circuit_open(job, task, finding)
        assert controller.recovery_circuit_open(store.get('jobs', 'j'), task, finding)
    assert store.get('jobs', 'j')['status'] == 'blocked'
    with patch.object(scheduler.runner, 'source_hash', return_value='v2'):
        assert not controller.recovery_circuit_open(store.get('jobs', 'j'), task, finding)
    store.close()


def test_missing_session_retries_with_fresh_session(tmp_path, monkeypatch):
    import contextlib
    from unittest.mock import Mock
    task = SimpleNamespace(method_dir=tmp_path, log=Mock())
    session = tmp_path / 'reproduction/agents/implementer/session.json'
    session.parent.mkdir(parents=True)
    session.write_text(json.dumps({'sessionId': 'old'}))
    config = {'budget': {'max_wall_minutes_per_run': 1}}
    monkeypatch.setattr(agent, 'load', lambda: config)
    monkeypatch.setattr(agent, '_worker_mcp', lambda *a, **kw: contextlib.nullcontext({'url': 'local'}))
    calls = []
    def run(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return agent.RunResult(session_id='old', reason='crash', error='session not found')
        return agent.RunResult(session_id='new', reason='completed')
    monkeypatch.setattr(agent, '_run_agent_cli', run)
    result = agent._run_agent(task, 'prompt', label='implementer', role='implementer', session_id='old')
    assert result.session_id == 'new'
    assert calls[1]['fresh_session'] is True and calls[1]['session_id'] is None
    assert not session.exists()


def test_model_switch_compaction_retries_once_with_fresh_session(tmp_path, monkeypatch):
    import contextlib
    from unittest.mock import Mock
    task = SimpleNamespace(method_dir=tmp_path, log=Mock())
    session = tmp_path / 'reproduction/agents/diagnoser/session.json'
    session.parent.mkdir(parents=True)
    session.write_text(json.dumps({'sessionId': 'old'}))
    monkeypatch.setattr(agent, 'load', lambda: {'budget': {'max_wall_minutes_per_run': 1}})
    monkeypatch.setattr(agent, '_worker_mcp', lambda *a, **kw: contextlib.nullcontext({'url': 'local'}))
    calls = []
    def run(*args, **kwargs):
        calls.append(kwargs)
        return agent.RunResult(session_id='old' if len(calls) == 1 else 'new', reason='error',
                               reached_model=True, error='{"code":"MODEL_SWITCH_COMPACTION_FAILED"}')
    monkeypatch.setattr(agent, '_run_agent_cli', run)
    result = agent._run_agent(task, 'prompt', label='diagnoser', role='diagnoser', session_id='old')
    assert result.session_id == 'new' and not result.ok
    assert len(calls) == 2
    assert calls[1]['session_id'] is None and calls[1]['fresh_session'] is True
    assert not session.exists()
    task.log.assert_called_once_with('worker/recovery', role='diagnoser',
                                     action='model_switch_compaction_failed', previous_session='old')


@pytest.mark.parametrize('error', ['CONTEXT_WINDOW_EXCEEDED', 'context_length_exceeded',
                                   'Maximum context length', 'context window exceeded'])
def test_context_exceeded_resets_session_and_retries_only_once(tmp_path, monkeypatch, error):
    import contextlib
    from unittest.mock import Mock
    task = SimpleNamespace(method_dir=tmp_path, log=Mock())
    session = tmp_path / 'reproduction/agents/diagnoser/session.json'
    session.parent.mkdir(parents=True)
    session.write_text(json.dumps({'sessionId': 'old'}))
    monkeypatch.setattr(agent, 'load', lambda: {'budget': {'max_wall_minutes_per_run': 1}})
    monkeypatch.setattr(agent, '_worker_mcp', lambda *a, **kw: contextlib.nullcontext({'url': 'local'}))
    run = Mock(side_effect=[agent.RunResult(session_id='old', reason='error', reached_model=True, error=error),
                            agent.RunResult(session_id='new', reason='error', reached_model=True, error=error)])
    monkeypatch.setattr(agent, '_run_agent_cli', run)
    result = agent._run_agent(task, 'prompt', label='diagnoser', role='diagnoser', session_id='old')
    assert result.session_id == 'new' and not result.ok
    assert run.call_count == 2
    assert run.call_args.kwargs['session_id'] is None and run.call_args.kwargs['fresh_session'] is True
    assert not session.exists()
    task.log.assert_called_once_with('worker/recovery', role='diagnoser', action='context_window_exceeded', previous_session='old')


def test_model_switch_compaction_does_not_retry_without_session(tmp_path, monkeypatch):
    import contextlib
    from unittest.mock import Mock
    task = SimpleNamespace(method_dir=tmp_path, log=Mock())
    monkeypatch.setattr(agent, 'load', lambda: {'budget': {'max_wall_minutes_per_run': 1}})
    monkeypatch.setattr(agent, '_worker_mcp', lambda *a, **kw: contextlib.nullcontext({'url': 'local'}))
    run = Mock(return_value=agent.RunResult(session_id=None, reason='error',
                                            error='MODEL_SWITCH_COMPACTION_FAILED'))
    monkeypatch.setattr(agent, '_run_agent_cli', run)
    agent._run_agent(task, 'prompt', label='diagnoser', role='diagnoser')
    assert run.call_count == 1
    task.log.assert_not_called()


def test_worker_guard_blocks_after_unsafe_change(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, Mock
    controller = object.__new__(scheduler.Scheduler)
    controller.session_locks = {}
    controller.model_slots = asyncio.Semaphore(1)
    async def thread(fn, *args):
        return fn(*args)
    controller.thread = thread
    controller._run_worker = AsyncMock(return_value={'ok': True})
    baseline = Mock()
    check = Mock(return_value=['modified protected.py'])
    monkeypatch.setattr(scheduler.guard, 'baseline', baseline)
    monkeypatch.setattr(scheduler.guard, 'check', check)
    monkeypatch.setattr(scheduler.guard, 'restore_hint', lambda changes, task_id: ', '.join(changes))
    import pytest
    with pytest.raises(scheduler.GuardViolation, match='protected.py'):
        asyncio.run(controller.run_worker({'id': 'j'}, SimpleNamespace(id='t'), 'implementer'))
    baseline.assert_called_once()
    check.assert_called_once()


def test_resource_recovery_blocks_across_attempts_without_changes(tmp_path):
    from unittest.mock import Mock
    store = Store(tmp_path / 'state.sqlite3')
    store.put('jobs', {'id': 'j', 'stage': 'EVALUATE', 'status': 'queued', 'attemptId': 'first'})
    controller = object.__new__(scheduler.Scheduler)
    controller.store = store
    controller.fail_fast_on_resource = False
    task = SimpleNamespace(method_dir=tmp_path, method='Example', set=Mock(), log=Mock())
    finding = {'category': 'resource', 'message': 'stalled', 'evidence': []}
    assert controller.route_runtime_failure('j', task, [finding])
    assert store.get('jobs', 'j')['stage'] == 'DIAGNOSE'
    assert not controller.route_runtime_failure('j', task, [finding])
    store.update('jobs', 'j', stage='EVALUATE', attemptId='second')
    assert controller.route_runtime_failure('j', task, [finding])
    assert store.get('jobs', 'j')['status'] == 'blocked'
    store.close()
