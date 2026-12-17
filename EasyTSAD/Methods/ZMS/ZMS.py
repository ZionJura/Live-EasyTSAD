"""EasyTSAD adapter for the Merlion ZMS detector used by TAB."""

import numpy as np
import pandas as pd
from merlion.models.anomaly.zms import ZMS as MerlionZMS, ZMSConfig
from merlion.utils import TimeSeries

from .. import BaseMethod
from ...Runtime.Progress import report_progress


def _values(data):
    values = np.asarray(data, dtype=float)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError("ZMS requires a univariate time series")
    if not np.isfinite(values).all():
        raise ValueError("ZMS requires finite input values")
    return values


def _timestamps(data, split, length):
    values = getattr(data, split)
    index = getattr(values, "index", None)
    if not isinstance(index, pd.DatetimeIndex):
        index = getattr(data, split + "_time", None)
    if index is None:
        return None
    try:
        # Numeric timestamps have unspecified units in TSData; do not guess them.
        if np.asarray(index).dtype.kind in "iuf":
            return None
        index = pd.DatetimeIndex(pd.to_datetime(index, utc=True)).tz_localize(None)
    except (TypeError, ValueError, OverflowError):
        return None
    if len(index) != length or index.hasnans or not index.is_monotonic_increasing or not index.is_unique:
        return None
    return index


class ZMS(BaseMethod):
    def __init__(self, params: dict):
        super().__init__()
        self.params = dict(params)
        self.model = None
        self._score = None
        self._train_length = None
        self._test_index = None

    def train_valid_phase(self, tsTrain):
        train = _values(tsTrain.train)
        test_length = len(tsTrain.test)
        train_index = _timestamps(tsTrain, "train", len(train))
        test_index = _timestamps(tsTrain, "test", test_length)
        if (train_index is None or test_index is None or
                (len(train_index) and len(test_index) and train_index[-1] >= test_index[0])):
            index = pd.date_range("2000-01-01", periods=len(train) + test_length, freq="s")
            train_index, test_index = index[:len(train)], index[len(train):]
        frame = pd.DataFrame({"value": train}, index=train_index)
        series = TimeSeries.from_pd(frame)
        model = MerlionZMS(ZMSConfig(**self.params))
        self.model = None
        self._score = None

        # Merlion's public fitting call exposes no batch, iteration, or callback hook.
        report_progress("Merlion ZMS train", unit="call", completed=0, total=1, device="cpu")
        model.train(series)
        report_progress("Merlion ZMS train", unit="call", completed=1, total=1, device="cpu")

        self.model = model
        self._train_length = len(train)
        self._test_index = test_index

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("ZMS must be trained before scoring")
        self._score = None
        test = _values(tsData.test)
        if len(test) != len(self._test_index):
            raise ValueError("Test length differs from the data supplied during training")
        frame = pd.DataFrame({"value": test}, index=self._test_index)
        series = TimeSeries.from_pd(frame)

        # Merlion's public scoring call exposes no batch, iteration, or callback hook.
        report_progress("Merlion ZMS get_anomaly_score", unit="call", completed=0, total=1, device="cpu")
        result = self.model.get_anomaly_score(series)
        report_progress("Merlion ZMS get_anomaly_score", unit="call", completed=1, total=1, device="cpu")

        # Reindex against the test curve so scores remain right-aligned and length stable.
        scores = result.to_pd().reindex(series.to_pd().index, fill_value=0)
        if scores.shape[1] != 1:
            raise ValueError("Merlion ZMS returned more than one score column")
        values = scores.to_numpy(dtype=float).reshape(-1)
        if not np.isfinite(values).all():
            raise FloatingPointError("Merlion ZMS returned nonfinite anomaly scores")
        self._score = values

    def anomaly_score(self):
        return self._score
