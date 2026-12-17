"""Bridge for comparing the retained Merlion VAE implementation."""

import numpy as np
import pandas as pd
from merlion.utils import TimeSeries


def score(module, probe):
    train = np.asarray(probe["train"])
    values = np.asarray(probe["values"])
    if train.ndim == 1:
        train = train[:, None]
    if values.ndim == 1:
        values = values[:, None]
    columns = [f"value_{i}" for i in range(train.shape[1])]
    start = pd.Timestamp("2000-01-01")
    train_frame = pd.DataFrame(train, index=pd.date_range(start, periods=len(train), freq="s"), columns=columns, dtype=float)
    test_frame = pd.DataFrame(values, index=pd.date_range(start + pd.to_timedelta(len(train), unit="s"), periods=len(values), freq="s"), columns=columns, dtype=float)
    model = module.VAE(module.VAEConfig(**probe.get("params", {})))
    model.train(TimeSeries.from_pd(train_frame))
    result = model.get_anomaly_score(TimeSeries.from_pd(test_frame))
    return result.to_pd().reindex(test_frame.index, fill_value=0).to_numpy().reshape(-1)
