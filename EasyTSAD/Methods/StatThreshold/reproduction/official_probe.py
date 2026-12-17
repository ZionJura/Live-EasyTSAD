"""Bridge a deterministic probe to the retained Merlion implementation."""

import numpy as np
import pandas as pd
from merlion.utils import TimeSeries


def score(module, probe):
    def frame(values, start):
        values = np.asarray(values)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1:
            raise ValueError("StatThreshold requires a univariate time series")
        index = pd.date_range("2000-01-01", periods=len(values), freq="s")
        if start:
            index = index + pd.to_timedelta(start, unit="s")
        return pd.DataFrame({"value": values}, index=index)

    train = frame(probe["train"], 0)
    values = frame(probe["values"], len(train))
    model = module.StatThreshold(module.StatThresholdConfig(**probe.get("params", {})))
    model.train(TimeSeries.from_pd(train))
    result = model.get_anomaly_score(TimeSeries.from_pd(values))
    scores = result.to_pd().reindex(values.index, fill_value=0)
    if scores.shape[1] != 1:
        raise ValueError("StatThreshold returned more than one score per timestamp")
    return np.abs(scores.iloc[:, 0].to_numpy())
