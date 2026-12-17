"""Bridge deterministic probe inputs to the retained KMeans implementation."""

from types import SimpleNamespace

import numpy as np


def score(module, probe):
    def field(name, default=None):
        if isinstance(probe, dict):
            return probe.get(name, default)
        return getattr(probe, name, default)

    train = np.asarray(field("train"))
    values = np.asarray(field("values"))
    model = module.KMeans(field("params", {}) or {})
    model.train_valid_phase(SimpleNamespace(train=train))
    model.test_phase(SimpleNamespace(test=values))
    return np.asarray(model.anomaly_score()).reshape(-1)
