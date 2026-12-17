"""Dynamic bridge to the retained telemanom implementation."""
from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def _config(probe: dict) -> SimpleNamespace:
    """Build only the upstream Config attributes consumed by its classes."""
    return SimpleNamespace(
        train=True,
        predict=True,
        use_id="probe",
        batch_size=int(probe.get("batch_size", 8)),
        window_size=int(probe.get("window_size", 2)),
        smoothing_perc=float(probe.get("smoothing_perc", 0.05)),
        error_buffer=int(probe.get("error_buffer", 100)),
        loss_metric=probe.get("loss_metric", "mse"),
        optimizer=probe.get("optimizer", "adam"),
        validation_split=float(probe.get("validation_split", 0.2)),
        dropout=float(probe.get("dropout", 0.3)),
        lstm_batch_size=int(probe.get("lstm_batch_size", 16)),
        epochs=int(probe.get("epochs", 2)),
        layers=list(probe.get("layers", [8, 8])),
        patience=int(probe.get("patience", 1)),
        min_delta=float(probe.get("min_delta", 0.0003)),
        l_s=int(probe.get("l_s", 8)),
        n_predictions=int(probe.get("n_predictions", 1)),
        p=float(probe.get("p", 0.13)),
    )


def score(module, probe):
    """Run retained upstream training, forecasting, and error smoothing.

    The controller binds the retained upstream package when invoking this
    bridge. All files written by the official implementation are isolated in a
    temporary working directory.
    """
    del module
    values = np.asarray(probe["values"], dtype=np.float32)
    train = np.asarray(probe.get("train", probe["values"]), dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if train.ndim == 1:
        train = train[:, None]
    if values.ndim != 2 or train.ndim != 2 or values.shape[1] != train.shape[1]:
        raise ValueError("train and values must be two-dimensional with equal feature counts")

    _set_seed(int(probe.get("seed", 42)))
    config = _config(probe)
    l_s, n_predictions = config.l_s, config.n_predictions
    if len(train) <= l_s + n_predictions or len(values) <= l_s + n_predictions:
        raise ValueError("probe streams must exceed l_s + n_predictions")
    if config.window_size < 1 or config.batch_size < 1:
        raise ValueError("batch_size and window_size must be positive")

    with tempfile.TemporaryDirectory(prefix="telemanom-official-probe-") as scratch:
        root = Path(scratch)
        for path in (root / "data" / "probe" / "models",
                     root / "data" / "probe" / "y_hat",
                     root / "data" / "probe" / "smoothed_errors",
                     root / "data" / "logs"):
            path.mkdir(parents=True)
        from telemanom.channel import Channel
        from telemanom.modeling import Model
        from telemanom.errors import Errors

        channel = Channel(config, "probe")
        channel.train = train
        channel.test = values
        channel.shape_data(train, train=True)
        channel.shape_data(values, train=False)
        previous = os.getcwd()
        try:
            os.chdir(root)
            model = Model(config, "probe", channel)
            channel = model.batch_predict(channel)
            errors = Errors(channel, config, "probe")
        finally:
            os.chdir(previous)

    continuous = np.asarray(errors.e_s, dtype=np.float64)
    expected = len(values) - l_s - n_predictions
    if continuous.ndim != 1 or len(continuous) != expected:
        raise ValueError("upstream error trace has unexpected length")
    if not np.isfinite(continuous).all():
        raise ValueError("upstream error trace contains non-finite values")

    aligned = np.zeros(len(values), dtype=np.float64)
    aligned[l_s:l_s + expected] = continuous
    if l_s + expected < len(aligned):
        aligned[l_s + expected:] = continuous[-1]
    return aligned
