"""Thin adapter from a deterministic controller probe to a bound AR module."""
import numpy as np


def score(module, probe):
    values = np.asarray(probe["values"], dtype=float)
    train = np.asarray(probe.get("train", probe["values"]), dtype=float)
    if values.ndim != 1 or train.ndim != 1 or not len(values) or not len(train):
        raise ValueError("train and values must be non-empty one-dimensional arrays")

    direct = getattr(module, "score", None)
    if callable(direct):
        scores = np.asarray(direct(values), dtype=float).reshape(-1)
    else:
        from EasyTSAD.DataFactory import TSData

        params = {"p": 16, "batch_size": 128, "epochs": 100, "lr": 0.001}
        params.update(probe.get("params", {}))
        p = params["p"]
        if len(train) <= p or len(values) <= p:
            raise ValueError("train and values must be longer than the AR window")
        data = TSData(train, train.copy(), values, np.zeros(len(train), dtype=int),
                      np.zeros(len(train), dtype=int), np.zeros(len(values), dtype=int), {})
        model = module.AR(params)
        model.train_valid_phase(data)
        model.test_phase(data)
        scores = np.asarray(model.anomaly_score(), dtype=float).reshape(-1)
        if len(scores) != len(values) - p:
            raise ValueError("official AR returned an unexpected number of window scores")
        # AR predicts the value at index p from the preceding p observations.
        scores = np.concatenate((np.zeros(p, dtype=float), scores))
    if len(scores) != len(values) or not np.isfinite(scores).all():
        raise ValueError("official implementation returned misaligned or non-finite scores")
    return scores
