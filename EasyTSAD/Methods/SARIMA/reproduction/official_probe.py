"""Probe bridge for the retained flat SARIMA implementation."""

from types import SimpleNamespace

import numpy as np


def score(module, probe):
    np.random.seed(probe.get("seed", 42))
    params = {"enable_threshold": 0, "max_forecast_steps": 24}
    params.update(probe.get("params", {}))
    detector = module.SARIMA(params)
    data = SimpleNamespace(train=np.asarray(probe["train"]),
                           test=np.asarray(probe["values"]))
    detector.train_valid_phase(data)
    detector.test_phase(data)
    return detector.anomaly_score()
