"""Bridge deterministic inputs to the retained KNN implementation."""

from types import SimpleNamespace

import numpy as np


def score(module, probe):
    """Fit and score through the supplied implementation's EasyTSAD interface."""
    model = module.KNN(probe.get("params", {}))
    model.train_valid_phase(SimpleNamespace(train=np.asarray(probe["train"])))
    model.test_phase(SimpleNamespace(test=np.asarray(probe["values"])))
    return np.asarray(model.anomaly_score(), dtype=float).reshape(-1)
