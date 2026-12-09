"""EasyTSAD adapter for TAB's Merlion LSTM encoder-decoder baseline."""

import random

import numpy as np
import pandas as pd
import torch
from merlion.models.anomaly.lstm_ed import LSTMED as MerlionLSTMED
from merlion.models.anomaly.lstm_ed import LSTMEDConfig
from merlion.utils import TimeSeries

from .. import BaseMethod
from ...Runtime.Progress import report_progress


class LSTMED(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.seed = int(params.get("seed", 2021))
        self.model = None
        self._scores = None
        self._train_length = None
        self._channels = None

    @staticmethod
    def _frame(values, start=0, channels=None):
        values = np.asarray(values)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("LSTMED expects a time-by-channel numeric array")
        if channels is not None and values.shape[1] != channels:
            raise ValueError("LSTMED test channel count must match training")
        if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
            raise ValueError("LSTMED inputs must contain finite numeric values")
        index = pd.date_range("1970-01-01", periods=len(values), freq="s")
        index = index + pd.to_timedelta(start, unit="s")
        return pd.DataFrame(values, index=index, columns=[f"value_{i}" for i in range(values.shape[1])])

    def train_valid_phase(self, tsTrain):
        frame = self._frame(tsTrain.train)
        if len(frame) == 0:
            raise ValueError("LSTMED requires nonempty training data")
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.model = MerlionLSTMED(LSTMEDConfig())
        self._train_length = len(frame)
        self._channels = frame.shape[1]
        self._scores = None
        # Merlion's public train call does not expose a progress callback.
        report_progress("merlion_train_start")
        self.model.train(TimeSeries.from_pd(frame))
        report_progress("merlion_train_complete")

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("LSTMED must be trained before scoring")
        frame = self._frame(tsData.test, self._train_length, self._channels)
        self._scores = None
        if frame.empty:
            self._scores = np.empty(0, dtype=float)
            return
        # Merlion's public scoring call does not expose a progress callback.
        report_progress("merlion_get_anomaly_score_start")
        result = self.model.get_anomaly_score(TimeSeries.from_pd(frame)).to_pd()
        report_progress("merlion_get_anomaly_score_complete")
        if result.shape[1] != 1:
            raise ValueError("Merlion LSTMED must return one anomaly score column")
        scores = result.reindex(frame.index, fill_value=0).iloc[:, 0].to_numpy(dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("Merlion LSTMED returned nonfinite anomaly scores")
        self._scores = np.abs(scores)

    def anomaly_score(self):
        return self._scores
