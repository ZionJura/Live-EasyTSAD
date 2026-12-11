"""Execute paired probes and compare their anomaly score trajectories."""
from __future__ import annotations

import hashlib
import json
import subprocess

from .config import isolated_subprocess_env, runtime_scratch
import sys
import os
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
import contextlib, hashlib, json, sys, types, os, random
path, expected, bridge, bridge_hash, mode, method_name, params_json = sys.argv[1:]
raw = open(path, "rb").read()
if hashlib.sha256(raw).hexdigest() != expected:
    raise ValueError("bound source SHA-256 mismatch")
module = types.ModuleType("bound_probe")
module.__file__ = path
sys.modules[module.__name__] = module
sys.path.insert(0, __import__("os").path.dirname(path))
if mode == 'base_method':
    import EasyTSAD.DataFactory
    import EasyTSAD.Methods
    package_name = 'EasyTSAD.Methods.' + method_name
    package = types.ModuleType(package_name)
    package.__path__ = [os.path.dirname(path)]
    package.__package__ = package_name
    sys.modules[package_name] = package
    module.__package__ = package_name
with contextlib.redirect_stdout(sys.stderr):
    exec(compile(raw, path, "exec"), module.__dict__)
    probe = json.load(sys.stdin)
    random.seed(probe['seed'])
    try:
        import numpy as np
        np.random.seed(probe['seed'])
        import torch
        torch.manual_seed(probe['seed'])
        torch.set_num_threads(1)
    except ImportError:
        pass
    if bridge:
        bridge_raw = open(bridge, 'rb').read()
        if hashlib.sha256(bridge_raw).hexdigest() != bridge_hash:
            raise ValueError('bound adapter SHA-256 mismatch')
        adapter = types.ModuleType('bound_adapter')
        adapter.__file__ = bridge
        exec(compile(bridge_raw, bridge, 'exec'), adapter.__dict__)
        result = adapter.score(module, probe)
    elif mode == 'base_method':
        from EasyTSAD.DataFactory import TSData
        values = np.asarray(probe['values'])
        train = np.asarray(probe.get('train', probe['values']))
        labels = np.zeros(len(values), dtype=int)
        data = TSData(train, train.copy(), values, np.zeros(len(train), dtype=int), np.zeros(len(train), dtype=int), labels, {})
        obj = getattr(module, method_name)(json.loads(params_json))
        obj.train_valid_phase(data)
        obj.test_phase(data)
        result = obj.anomaly_score()
    else:
        result = module.score(probe["values"])
    if hasattr(result, "tolist"):
        result = result.tolist()
print(json.dumps({"scores": result}, allow_nan=False))
'''


def verify_dynamic(official, reproduced, seed=42, length=256, *, official_python=None, reproduced_python=None,
                   official_adapter_path=None, reproduced_adapter_path=None, probe_data=None,
                   official_mode='score', reproduced_mode='score', official_method=None, reproduced_method=None,
                   official_params=None, reproduced_params=None):
    """Execute source files exposing score(values); callables are test-only evidence."""
    probe = probe_input(seed, length)
    if probe_data is not None:
        train, test = probe_data
        probe['train'] = np.asarray(train).tolist()
        probe['values'] = np.asarray(test).tolist()
        length = len(probe['values'])
        probe['anomaly_positions'] = []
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
            bridge = official_adapter_path if role == 'official' else reproduced_adapter_path
            bridge_path = Path(bridge).resolve(strict=True) if bridge else None
            bridge_hash = hashlib.sha256(bridge_path.read_bytes()).hexdigest() if bridge_path else ''
            interpreter = (official_python if role == 'official' else reproduced_python) or sys.executable
            mode_name = official_mode if role == 'official' else reproduced_mode
            method = (official_method if role == 'official' else reproduced_method) or path.stem
            params = (official_params if role == 'official' else reproduced_params) or {}
            with runtime_scratch('verify-dynamic') as scratch:
                work = scratch / 'work'
                work.mkdir()
                env = {**isolated_subprocess_env(os.environ, tmp_dir=scratch / 'tmp'), 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
                env['PYTHONPATH'] = str(Path(__file__).resolve().parents[3])
                result = subprocess.run([str(interpreter), '-B', '-c', _CHILD, str(path), hashes[role],
                                     str(bridge_path or ''), bridge_hash, mode_name, method, json.dumps(params)],
                                    input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120, check=False, env=env, cwd=work)
            if result.returncode:
                raise ValueError(f'{role} probe failed: {result.stderr.decode(errors="replace")[-1000:]}')
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[role]:
                raise ValueError(f'{role} source changed during execution')
            if bridge_path and hashlib.sha256(bridge_path.read_bytes()).hexdigest() != bridge_hash:
                raise ValueError(f'{role} adapter changed during execution')
            hashes[role + '_adapter'] = bridge_hash or None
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
                                      'reproduced_source_sha256': hashes['reproduced'],
                                      'adapter_sha256': hashes.get('official_adapter'),
                                      'reproduced_adapter_sha256': hashes.get('reproduced_adapter'),
                                      'execution_mode': mode, 'probe': probe},
            'trace_match': match, 'traces': traces, 'evidence_coverage': 1.0,
            'continuous_dynamic_score': {'basis': 'paired_trace_match', 'coverage': 1.0, 'evidence_coverage': 1.0,
                                         'components': components, 'formal_dynamic_score': score, 'score_valid': True}}
