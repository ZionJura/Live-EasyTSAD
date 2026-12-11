"""A stable, evidence-bearing handoff to the diagnostic worker."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Literal

Trigger = Literal['env_failure', 'missing_param', 'code_error', 'audit_reject']
SKILLS = {'env_failure': 'diagnose-env', 'missing_param': 'diagnose-params',
          'code_error': 'diagnose-code', 'audit_reject': 'diagnose-audit'}


@dataclass(frozen=True)
class DiagnosticPacket:
    trigger: Trigger
    error_fingerprint: str
    evidence_summary: object
    allowed_write_paths: list[str]
    retrieved_memories: list = field(default_factory=list)

    def __post_init__(self):
        if self.trigger not in SKILLS:
            raise ValueError(f'Unknown diagnostic trigger: {self.trigger}')

    @property
    def skill(self) -> str:
        return SKILLS[self.trigger]

    def as_dict(self) -> dict:
        return asdict(self)


def packet_from_findings(findings, allowed_write_paths, retrieved_memories=None):
    findings = findings or []
    categories = {item.get('category') for item in findings if isinstance(item, dict)}
    trigger = ('env_failure' if 'environment' in categories else
               'missing_param' if categories & {'params', 'parameters', 'missing_param'} else
               'audit_reject' if categories & {'audit', 'fidelity', 'audit_reject'} else 'code_error')
    evidence = json.dumps(findings, sort_keys=True, ensure_ascii=False, default=str)
    return DiagnosticPacket(trigger, hashlib.sha256(evidence.encode()).hexdigest(), findings,
                            list(allowed_write_paths), list(retrieved_memories or []))
