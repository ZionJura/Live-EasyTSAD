"""Evidence-gated, deterministic integration memory stored alongside harness state."""
from __future__ import annotations

import hashlib
import json
import re

from .skill_loader import load_skill
from .store import identity
from .task import now

KINDS = {'adapter_prototype', 'env_recipe', 'error_patch', 'audit_pitfall'}
VALIDATIONS = {'FAST_PROBE', 'FULL_EVAL', 'AUDIT'}
ROLE_KINDS = {'research': {'adapter_prototype', 'env_recipe'},
              'implement': {'adapter_prototype', 'env_recipe'},
              'diagnose': {'error_patch', 'audit_pitfall'}}


def record_memory(store, *, kind, fingerprint, paradigm='', framework='', tags=(),
                  summary_md, evidence_ref, validation=None, succeeded=True):
    if kind not in KINDS or not fingerprint or not summary_md or not evidence_ref:
        raise ValueError('Memory requires a valid kind, fingerprint, summary and evidence')
    if kind == 'audit_pitfall':
        if validation != 'AUDIT' or succeeded:
            raise ValueError('Audit pitfalls require an audit rejection')
    elif validation not in VALIDATIONS or not succeeded:
        raise ValueError('Positive memories require successful validation')
    timestamp = now()
    tags = sorted(set(str(tag).lower() for tag in tags if str(tag).strip()))
    with store.lock:
        store.db.execute('''INSERT INTO memories
            (id,kind,paradigm,framework,fingerprint,tags,summary_md,evidence_ref,success_count,fail_count,created_at,updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(kind,fingerprint,paradigm,framework) DO UPDATE SET
            tags=excluded.tags, summary_md=excluded.summary_md, evidence_ref=excluded.evidence_ref,
            updated_at=excluded.updated_at''',
            (identity('mem'), kind, paradigm or '', framework or '', fingerprint, json.dumps(tags),
             summary_md, str(evidence_ref), 1, 0, timestamp, timestamp))
        row = store.db.execute('SELECT * FROM memories WHERE kind=? AND fingerprint=? AND paradigm=? AND framework=?',
                               (kind, fingerprint, paradigm or '', framework or '')).fetchone()
    return _decode(row)


def _decode(row):
    result = dict(row)
    result['tags'] = json.loads(result['tags'])
    return result


def retrieve_memories(store, role, *, paradigm='', framework='', fingerprint='', trigger='', limit=3):
    role = role.lower()
    role = {'hyperparameters': 'research', 'interface': 'research', 'environment': 'research',
            'implementer': 'implement', 'adapt': 'implement', 'diagnoser': 'diagnose'}.get(role, role)
    kinds = ROLE_KINDS.get(role, set())
    if not kinds or limit <= 0:
        return []
    with store.lock:
        rows = [_decode(row) for row in store.db.execute('SELECT * FROM memories')]
    words = set(re.findall(r'[\w]+', trigger.lower()))
    def score(item):
        exact = bool(fingerprint and item['fingerprint'] == fingerprint)
        keywords = set(re.findall(r'[\w]+', ' '.join(item['tags']) + ' ' + item['summary_md'].lower()))
        return (exact, len(words & keywords), item['success_count'] - item['fail_count'],
                item['success_count'], item['updated_at'], item['id'])
    eligible = [item for item in rows if item['kind'] in kinds
                and (not paradigm or item['paradigm'] == paradigm)
                and (not framework or item['framework'] == framework)
                and item['fail_count'] < 3]
    return sorted(eligible, key=score, reverse=True)[:limit]


def record_outcome(store, memory_ids, succeeded: bool):
    column = 'success_count' if succeeded else 'fail_count'
    with store.lock:
        for memory_id in set(memory_ids):
            # fail_count represents consecutive failures, reset after successful use.
            reset = ', fail_count=0' if succeeded else ''
            store.db.execute(f'UPDATE memories SET {column}={column}+1{reset}, updated_at=? WHERE id=?',
                             (now(), memory_id))


def distill_experience(store, *, trigger, paradigm='', framework='', fingerprint='',
                       evidence_ref, evidence, validation=None, llm=None):
    """Distill only a verified completion, verified repair, or audit rejection.

    The optional callback receives the skill text and structured evidence and returns
    a mapping of kind to {summary_md, tags}; missing entries use deterministic rules.
    """
    if trigger == 'audit_pass' and validation == 'AUDIT':
        kinds = ('adapter_prototype', 'env_recipe')
    elif trigger == 'repair_verified' and validation in VALIDATIONS:
        kinds = ('error_patch',)
    elif trigger == 'audit_reject' and validation == 'AUDIT':
        kinds = ('audit_pitfall',)
    else:
        raise ValueError('Unsupported or unverified distillation trigger')
    payload = {'trigger': trigger, 'paradigm': paradigm, 'framework': framework,
               'fingerprint': fingerprint, 'evidence_ref': str(evidence_ref), 'evidence': evidence}
    distilled = llm(load_skill('distill/SKILL.md'), payload) if llm else {}
    if not isinstance(distilled, dict):
        raise ValueError('Distiller callback must return a mapping')
    encoded = json.dumps(evidence, ensure_ascii=False, sort_keys=True, default=str)
    fingerprint = fingerprint or hashlib.sha256(encoded.encode()).hexdigest()
    results = []
    for kind in kinds:
        entry = distilled.get(kind) or {}
        if not isinstance(entry, dict):
            raise ValueError('Distilled memory must be a mapping')
        summary = entry.get('summary_md') or f'{kind}: {encoded[:3000]}'
        tags = entry.get('tags') or [trigger, paradigm, framework]
        results.append(record_memory(store, kind=kind, fingerprint=fingerprint, paradigm=paradigm,
                                     framework=framework, tags=tags, summary_md=summary,
                                     evidence_ref=evidence_ref, validation=validation,
                                     succeeded=trigger != 'audit_reject'))
    return results
