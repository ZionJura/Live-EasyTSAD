"""Execute paired probes and compare their anomaly score trajectories."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np


def probe_input(seed=42, length=256):
    if length < 32:
        raise ValueError('probe length must be at least 32')
    rng = np.random.default_rng(seed)
    values = np.sin(np.arange(length) * .12) + rng.normal(0, .05, length)
    positions = [length // 3, 2 * length // 3]
    values[positions] += [4., -4.]
    return {'seed': seed, 'values': values.tolist(), 'anomaly_positions': positions}


def _ranks(a):
    order = np.argsort(a, kind='stable')
    ranks = np.empty(len(a), dtype=float)
    sorted_a = a[order]
    start = 0
    while start < len(a):
        end = start + 1
        while end < len(a) and sorted_a[end] == sorted_a[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def _corr(a, b):
    return float(np.clip(np.corrcoef(a, b)[0, 1], -1, 1))


def trace_match(official, reproduced, positions):
    a, b = np.asarray(official, dtype=float), np.asarray(reproduced, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) < 3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('traces must be finite one-dimensional arrays of equal length >= 3')
    if np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return {'score': 0., 'non_degenerate': False, 'differences': ['constant or zero trace'], 'components': {}}
    pearson, spearman = _corr(a, b), _corr(_ranks(a), _ranks(b))
    scale = max(float(np.mean(np.abs(a))), float(np.std(a)), 1e-12)
    l1 = float(np.mean(np.abs(a - b)) / scale)
    k = max(1, min(len(positions), len(a)))
    peaks_a, peaks_b = set(np.argsort(a)[-k:].tolist()), set(np.argsort(b)[-k:].tolist())
    peak = len(peaks_a & peaks_b) / k
    components = {'pearson': {'value': pearson, 'score': max(0., pearson) * 100},
                  'spearman': {'value': spearman, 'score': max(0., spearman) * 100},
                  'normalized_l1': {'value': l1, 'score': max(0., 1 - l1) * 100},
                  'peak_overlap': {'value': peak, 'score': peak * 100}}
    score = sum(c['score'] for c in components.values()) / len(components)
    worst = np.argsort(np.abs(a - b))[-min(5, len(a)):][::-1].tolist()
    return {'score': round(score, 4), 'non_degenerate': True, 'components': components,
            'differences': {'largest_absolute_error_indices': worst, 'official_peaks': sorted(peaks_a), 'reproduced_peaks': sorted(peaks_b), 'injected_positions': positions}}


# The child hashes the exact bytes it compiles; it does not import a module by name.
_CHILD = r'''
import contextlib, hashlib, json, sys, types
path, expected = sys.argv[1:]
raw = open(path, "rb").read()
if hashlib.sha256(raw).hexdigest() != expected:
    raise ValueError("bound source SHA-256 mismatch")
module = types.ModuleType("bound_probe")
module.__file__ = path
sys.modules[module.__name__] = module
sys.path.insert(0, __import__("os").path.dirname(path))
with contextlib.redirect_stdout(sys.stderr):
    exec(compile(raw, path, "exec"), module.__dict__)
    probe = json.load(sys.stdin)
    result = module.score(probe["values"])
    if hasattr(result, "tolist"):
        result = result.tolist()
print(json.dumps({"scores": result}, allow_nan=False))
'''


def verify_dynamic(official, reproduced, seed=42, length=256):
    """Execute source files exposing score(values); callables are test-only evidence."""
    probe = probe_input(seed, length)
    raw = json.dumps(probe, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    modes = ['injected_callback' if callable(item) else 'bound_subprocess' for item in (official, reproduced)]
    if modes[0] != modes[1]:
        raise ValueError('both probe branches must use the same execution mode')
    mode = modes[0]
    runs, traces, hashes = {}, {}, {}
    for role, adapter in [('official', official), ('reproduced', reproduced)]:
        if mode == 'injected_callback':
            value = adapter(json.loads(raw))
            hashes[role] = None
        else:
            path = Path(adapter).resolve(strict=True)
            if not path.is_file():
                raise ValueError(f'{role} source must be a file')
            hashes[role] = hashlib.sha256(path.read_bytes()).hexdigest()
            result = subprocess.run([sys.executable, '-I', '-B', '-c', _CHILD, str(path), hashes[role]],
                                    input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120, check=False)
            if result.returncode:
                raise ValueError(f'{role} probe failed: {result.stderr.decode(errors="replace")[-1000:]}')
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[role]:
                raise ValueError(f'{role} source changed during execution')
            value = json.loads(result.stdout)
        traces[role] = value['scores'] if isinstance(value, dict) else value
        runs[role + '_run'] = {'status': 'passed', 'returncode': 0}
    match = trace_match(traces['official'], traces['reproduced'], probe['anomaly_positions'])
    if len(traces['official']) != length:
        raise ValueError('probe output length does not match input')
    score = match['score']
    components = match['components'] or {'non_degenerate': {'score': 0.}}
    probe_hash = hashlib.sha256(raw).hexdigest()
    return {**runs, 'method_run': runs['reproduced_run'], 'execution_mode': mode,
            'formal_dynamic_score': score, 'score_valid': True,
            'probe_config_validation': {'status': 'passed'}, 'probe_output_validation': {'status': 'passed'},
            'dynamic_input_binding': {'status': 'passed', 'sha256': probe_hash, 'probe_input_sha256': probe_hash,
                                      'official_source_sha256': hashes['official'],
                                      'reproduced_source_sha256': hashes['reproduced'], 'probe': probe},
            'trace_match': match, 'traces': traces, 'evidence_coverage': 1.0,
            'continuous_dynamic_score': {'basis': 'paired_trace_match', 'coverage': 1.0, 'evidence_coverage': 1.0,
                                         'components': components, 'formal_dynamic_score': score, 'score_valid': True}}
