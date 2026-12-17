"""Thin deterministic bridge for the retained MAD-GAN implementation.

The controller binds ``module`` to the retained upstream-compatible module.  The
upstream repository exposes script entry points, so this bridge first uses an
explicit callable exported by that binding when present and otherwise invokes
the bound EasyTSAD-compatible class.  Training and scoring logic remains in the
bound module.
"""
from __future__ import annotations

import inspect
import random

import numpy as np


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except (ImportError, AttributeError):
        pass


def _as_time_channels(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
        raise ValueError(f"{name} must be a non-empty time-by-channel array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _params(probe: dict) -> dict:
    params = dict(probe.get("params", {}))
    # Probe harnesses commonly cap training under one of these names.  Keep
    # the official default when no cap is supplied.
    for alias in ("epochs", "train_epochs", "num_epochs"):
        if alias in params:
            params["num_epochs"] = int(params[alias])
            break
    return params


def _call_bound_score(function, train: np.ndarray, values: np.ndarray, params: dict, probe: dict):
    """Call a controller-provided official score function by its signature."""
    signature = inspect.signature(function)
    names = set(signature.parameters)
    if "probe" in names:
        return function(probe)
    if {"train", "values"}.issubset(names):
        kwargs = {"train": train, "values": values}
        if "params" in names:
            kwargs["params"] = params
        return function(**kwargs)
    if len(signature.parameters) == 1:
        return function(values)
    if len(signature.parameters) == 2:
        return function(train, values)
    return function(train, values, params)


def _align(scores, length: int) -> np.ndarray:
    result = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(result) < length:
        # Windowed official implementations omit the initial warm-up region;
        # retain one score per input timestamp by left padding with zero.
        result = np.pad(result, (length - len(result), 0), constant_values=0.0)
    elif len(result) > length:
        result = result[-length:]
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    if len(result) != length:
        raise ValueError("official MAD-GAN returned misaligned scores")
    return result


def score(module, probe):
    """Run the retained MAD-GAN binding and return one score per test value."""
    train = _as_time_channels(probe["train"], "train")
    values = _as_time_channels(probe["values"], "values")
    seed = int(probe.get("seed", 42))
    params = _params(probe)
    _seed(seed)

    for name in ("run_probe", "score"):
        bound = getattr(module, name, None)
        if callable(bound):
            return _align(_call_bound_score(bound, train, values, params, probe), len(values))

    method_class = getattr(module, "MAD_GAN", None)
    if method_class is None:
        raise AttributeError("bound MAD-GAN module exports neither score nor MAD_GAN")

    from EasyTSAD.DataFactory import TSData

    data = TSData(
        train,
        train.copy(),
        values,
        np.zeros(len(train), dtype=np.int64),
        np.zeros(len(train), dtype=np.int64),
        np.zeros(len(values), dtype=np.int64),
        {},
    )
    method = method_class(params)
    method.train_valid_phase(data)
    method.test_phase(data)
    return _align(method.anomaly_score(), len(values))


__all__ = ["score"]
