"""EasyTSAD adapter for TAB's Merlion StatThreshold baseline."""

import numpy as np
import pandas as pd
from merlion.models.anomaly.stat_threshold import (
    StatThreshold as MerlionStatThreshold,
    StatThresholdConfig,
)
from merlion.utils import TimeSeries

from EasyTSAD.Methods import BaseMethod
from EasyTSAD.Runtime.Progress import report_progress


def _frame(values, start):
    values = np.asarray(values)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError("StatThreshold requires a univariate time series")
    index = pd.date_range("2000-01-01", periods=len(values), freq="s")
    if start:
        index = index + pd.to_timedelta(start, unit="s")
    return pd.DataFrame({"value": values}, index=index)


class StatThreshold(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.model = None
        self._train_length = None
        self._score = None

    def train_valid_phase(self, tsTrain):
        frame = _frame(tsTrain.train, 0)
        model = MerlionStatThreshold(StatThresholdConfig(**self.params))
        series = TimeSeries.from_pd(frame)
        # Merlion's train call has no progress callback.
        report_progress("Merlion StatThreshold.train", unit="call", completed=0, total=1)
        model.train(series)
        report_progress("Merlion StatThreshold.train", unit="call", completed=1, total=1)
        self.model = model
        self._train_length = len(frame)
        self._score = None

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("StatThreshold must be trained before scoring")
        frame = _frame(tsData.test, self._train_length)
        series = TimeSeries.from_pd(frame)
        # Merlion's get_anomaly_score call has no progress callback.
        report_progress("Merlion StatThreshold.get_anomaly_score", unit="call", completed=0, total=1)
        result = self.model.get_anomaly_score(series)
        report_progress("Merlion StatThreshold.get_anomaly_score", unit="call", completed=1, total=1)
        scores = result.to_pd().reindex(frame.index, fill_value=0)
        if scores.shape[1] != 1:
            raise ValueError("StatThreshold returned more than one score per timestamp")
        self._score = np.abs(scores.iloc[:, 0].to_numpy())

    def anomaly_score(self):
        return self._score
