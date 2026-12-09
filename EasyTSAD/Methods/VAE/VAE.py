"""EasyTSAD adapter for TAB's Merlion VAE baseline."""

import numpy as np
import pandas as pd
from merlion.models.anomaly.vae import VAE as MerlionVAE, VAEConfig
from merlion.utils import TimeSeries

from EasyTSAD.Methods import BaseMethod
from EasyTSAD.Runtime.Progress import report_progress


class VAE(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.model = None
        self._scores = None
        self._train_length = None
        self._columns = None

    def _frame(self, values, offset):
        values = np.asarray(values)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or not len(values):
            raise ValueError("VAE requires a nonempty time-major series")
        if self._columns is None:
            self._columns = [f"value_{i}" for i in range(values.shape[1])]
        if values.shape[1] != len(self._columns):
            raise ValueError("VAE train and test feature counts differ")
        index = pd.date_range("2000-01-01", periods=len(values), freq="s") + pd.to_timedelta(offset, unit="s")
        return pd.DataFrame(values, index=index, columns=self._columns, dtype=float)

    def train_valid_phase(self, tsTrain):
        self._columns = None
        self._scores = None
        frame = self._frame(tsTrain.train, 0)
        self._train_length = len(frame)
        self.model = MerlionVAE(VAEConfig(**self.params))
        series = TimeSeries.from_pd(frame)
        # Merlion's public train call does not expose a progress callback.
        report_progress("Merlion VAE train", unit="call", completed=0, total=1)
        self.model.train(series)
        report_progress("Merlion VAE train", unit="call", completed=1, total=1)

    def test_phase(self, tsData):
        if self.model is None or self._train_length is None:
            raise RuntimeError("VAE must be trained before scoring")
        frame = self._frame(tsData.test, self._train_length)
        series = TimeSeries.from_pd(frame)
        # Merlion's public scoring call does not expose a progress callback.
        report_progress("Merlion VAE get_anomaly_score", unit="call", completed=0, total=1)
        result = self.model.get_anomaly_score(series)
        report_progress("Merlion VAE get_anomaly_score", unit="call", completed=1, total=1)
        scores = result.to_pd().reindex(series.to_pd().index, fill_value=0)
        if scores.shape[1] != 1:
            raise ValueError("Merlion VAE must return one anomaly score per timestamp")
        self._scores = scores.to_numpy().reshape(-1)

    def anomaly_score(self):
        return self._scores
