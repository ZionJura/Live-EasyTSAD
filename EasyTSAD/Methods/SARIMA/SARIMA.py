"""EasyTSAD adapter for TAB's univariate Merlion SARIMA detector."""

import numpy as np
import pandas as pd

from .. import BaseMethod
from ...Runtime.Progress import report_progress


def _frame(values, start):
    values = np.asarray(values)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError("SARIMA supports one univariate series at a time")
    index = pd.date_range("2000-01-01", periods=len(values) + start, freq="s")[start:]
    return pd.DataFrame({"value": values}, index=index)


class SARIMA(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.params = {
            "enable_threshold": params.get("enable_threshold", 0),
            "max_forecast_steps": params.get("max_forecast_steps", 24),
        }
        self.model = None
        self._train_length = None
        self._score = None

    def train_valid_phase(self, tsData):
        from merlion.models.anomaly.forecast_based.sarima import SarimaDetector, SarimaDetectorConfig
        from merlion.utils import TimeSeries

        frame = _frame(tsData.train, 0)
        self._score = None
        self.model = None
        model = SarimaDetector(SarimaDetectorConfig(**self.params))
        series = TimeSeries.from_pd(frame)
        # Merlion's train call does not expose a progress callback.
        report_progress("merlion_train", unit="call", completed=0, total=1, device="cpu")
        model.train(series)
        report_progress("merlion_train", unit="call", completed=1, total=1, device="cpu")
        self.model = model
        self._train_length = len(frame)

    def test_phase(self, tsData):
        from merlion.utils import TimeSeries

        if self.model is None:
            raise RuntimeError("SARIMA must be trained before scoring")
        self._score = None
        frame = _frame(tsData.test, self._train_length)
        series = TimeSeries.from_pd(frame)
        # Merlion's get_anomaly_score call does not expose a progress callback.
        report_progress("merlion_get_anomaly_score", unit="call", completed=0, total=1, device="cpu")
        result = self.model.get_anomaly_score(series)
        report_progress("merlion_get_anomaly_score", unit="call", completed=1, total=1, device="cpu")
        aligned = result.to_pd().reindex(series.to_pd().index, fill_value=0)
        if aligned.shape[1] != 1:
            raise ValueError("SARIMA returned more than one score per timestamp")
        scores = aligned.to_numpy().reshape(-1)
        if not np.isfinite(scores).all():
            raise ValueError("SARIMA returned nonfinite anomaly scores")
        self._score = scores

    def anomaly_score(self):
        return self._score
