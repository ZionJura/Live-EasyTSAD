"""Probe bridge for the retained flat implementation.

The supplied module owns the implementation; this bridge only adapts inputs
and aligns complete-window scores to the right edge of each window.
"""
from types import SimpleNamespace

import numpy as np

from EasyTSAD.Runtime.Progress import report_progress


def score(module, probe):
    params = dict(probe.get('params', {}))
    train = np.asarray(probe['train'], dtype=float)
    values = np.asarray(probe['values'], dtype=float)
    method = module.Adversarial_HMM_augmentation(params)
    # The method has its own progress callbacks; these mark whole-call boundaries.
    report_progress('probe fitting', unit='fit', completed=0, total=1)
    method.train_valid_phase(SimpleNamespace(train=train))
    report_progress('probe fitting', unit='fit', completed=1, total=1)
    report_progress('probe scoring', unit='call', completed=0, total=1)
    method.test_phase(SimpleNamespace(test=values))
    scores = np.asarray(method.anomaly_score(), dtype=float).reshape(-1)
    report_progress('probe scoring', unit='call', completed=1, total=1)
    if not len(scores) or len(scores) > len(values):
        raise ValueError('Unexpected number of anomaly scores')
    return np.pad(scores, (len(values) - len(scores), 0), mode='edge')
