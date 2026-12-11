"""Pure dual-loop transition and repair-budget decisions.

The external stage names remain compatible with persisted controller state.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    phase: str
    repairs: int = 0
    max_repairs: int = 4
    failed: bool = False
    repair_target: str = 'IMPLEMENT'


@dataclass(frozen=True)
class Action:
    phase: str
    status: str = 'ready'
    consume_repair: bool = False


def normalize_phase(phase: str) -> str:
    return {'EVIDENCE': 'RESEARCH', 'SMOKE': 'EVALUATE',
            'ADAPT': 'IMPLEMENT', 'FULL_EVAL': 'EVALUATE', 'AUDIT': 'REPORT'}.get(phase, phase)


def advance(state: State, event: str) -> Action:
    phase = normalize_phase(state.phase)
    if event == 'success':
        next_phase = {'FETCH': 'RESEARCH', 'RESEARCH': 'IMPLEMENT', 'IMPLEMENT': 'FAST_PROBE',
                      'FAST_PROBE': 'EVALUATE', 'EVALUATE': 'REPORT', 'REPORT': 'DONE', 'DONE': 'DONE'}
        if phase not in next_phase:
            raise ValueError(f'No success transition from {phase}')
        result = next_phase[phase]
        return Action(result, 'done' if result == 'DONE' else 'ready')
    if event == 'audit_reject' and phase == 'REPORT':
        return Action('DIAGNOSE')
    if event == 'failure' and phase in {'FETCH', 'RESEARCH', 'IMPLEMENT', 'FAST_PROBE', 'EVALUATE', 'REPORT'}:
        return Action('DIAGNOSE')
    if phase == 'DIAGNOSE' and event in {'repair', 'report_only'}:
        if event == 'repair' and state.repairs < min(4, max(0, state.max_repairs)):
            return Action(normalize_phase(state.repair_target), consume_repair=True)
        if state.failed:
            return Action('DIAGNOSE', 'failed')
        return Action('EVALUATE' if state.repair_target == 'EVALUATE' else 'REPORT')
    raise ValueError(f'Invalid transition: {phase} / {event}')
