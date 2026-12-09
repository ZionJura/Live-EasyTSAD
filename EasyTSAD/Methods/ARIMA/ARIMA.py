"""EasyTSAD adapter backed by statsmodels' documented ARIMA estimator."""

import numpy as np

from .. import BaseMethod
from ...Runtime.Progress import report_progress


class ARIMA(BaseMethod):
    """Univariate ARIMA forecasting with absolute one-step residual scores."""

    def __init__(self, params: dict):
        super().__init__()
        params = params or {}
        self.order = tuple(params.get("order", (0, 0, 0)))
        self.seasonal_order = tuple(params.get("seasonal_order", (0, 0, 0, 0)))
        self.trend = params.get("trend", None)
        self.enforce_stationarity = params.get("enforce_stationarity", True)
        self.enforce_invertibility = params.get("enforce_invertibility", True)
        self.concentrate_scale = params.get("concentrate_scale", False)
        self.trend_offset = params.get("trend_offset", 1)
        self.missing = params.get("missing", "none")
        self.validate_specification = params.get("validate_specification", True)
        self.model = None
        self.results = None
        self._anomaly_score = None

    @staticmethod
    def _univariate(values, name):
        values = np.asarray(values, dtype=float)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1:
            raise ValueError(f"ARIMA supports one univariate {name} series at a time")
        return values

    def train_valid_phase(self, tsTrain):
        from statsmodels.tsa.arima.model import ARIMA as StatsmodelsARIMA

        train = self._univariate(tsTrain.train, "training")
        self._anomaly_score = None
        self.model = None
        self.results = None

        self.model = StatsmodelsARIMA(
            endog=train,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility,
            concentrate_scale=self.concentrate_scale,
            trend_offset=self.trend_offset,
            missing=self.missing,
            validate_specification=self.validate_specification,
        )
        # statsmodels.fit has no progress callback; report the named call boundary.
        report_progress("statsmodels_arima_fit", unit="call", completed=0, total=1, device="cpu")
        self.results = self.model.fit()
        report_progress("statsmodels_arima_fit", unit="call", completed=1, total=1, device="cpu")

    def test_phase(self, tsData):
        if self.results is None:
            raise RuntimeError("ARIMA must be trained before scoring")

        test = self._univariate(tsData.test, "test")
        scores = np.empty(test.shape[0], dtype=float)
        current = self.results
        total = int(test.shape[0])
        report_progress("arima_score", unit="timestamp", completed=0, total=total, device="cpu")
        for index, value in enumerate(test, 1):
            # Forecast before appending the current observation: this is the
            # one-step-ahead residual at the current test timestamp.
            forecast = np.asarray(current.forecast(steps=1), dtype=float).reshape(-1)
            prediction = float(forecast[0])
            if not np.isfinite(prediction):
                raise ValueError("statsmodels ARIMA returned a nonfinite forecast")
            scores[index - 1] = abs(float(value) - prediction)
            # Carry the observed point into the state for the next timestamp;
            # no refitting or label access is performed.
            current = current.append([value], refit=False)
            report_progress("arima_score", unit="timestamp", completed=index, total=total, device="cpu")
        self._anomaly_score = scores
        self.results = current

    def anomaly_score(self) -> np.ndarray:
        return self._anomaly_score
