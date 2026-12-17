"""Thin controller bridge for probing the retained official ZMS implementation."""

import numpy as np
import pandas as pd


def score(module, probe):
    """Run the retained ZMS implementation on deterministic train and test values."""
    train = np.asarray(probe["train"], dtype=float).reshape(-1)
    values = np.asarray(probe["values"], dtype=float).reshape(-1)
    params = dict(probe.get("params", {}))
    index = pd.date_range("2000-01-01", periods=len(train) + len(values), freq="s")
    train_series = pd.DataFrame({"value": train}, index=index[:len(train)])
    value_series = pd.DataFrame({"value": values}, index=index[len(train):])

    # A retained source may provide its own probe entrypoint.
    source_score = getattr(module, "score", None)
    if callable(source_score):
        result = source_score(train, values, params)
    else:
        detector_type = getattr(module, "ZMS")
        config_type = getattr(module, "ZMSConfig", None)
        detector = detector_type(config_type(**params) if config_type is not None else params)
        time_series_type = getattr(module, "TimeSeries")
        detector.train(time_series_type.from_pd(train_series))
        result = detector.get_anomaly_score(time_series_type.from_pd(value_series))

    if hasattr(result, "to_pd"):
        result = result.to_pd().reindex(value_series.index, fill_value=0).to_numpy()
    result = np.asarray(result, dtype=float).reshape(-1)
    if result.size < values.size:
        result = np.pad(result, (values.size - result.size, 0), constant_values=0)
    elif result.size > values.size:
        result = result[-values.size:]
    if not np.isfinite(result).all():
        raise FloatingPointError("official ZMS probe returned nonfinite scores")
    return result
