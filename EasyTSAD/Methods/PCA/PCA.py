"""EasyTSAD adapter for the upstream TAB PCA detector."""

import numpy as np

from .. import BaseMethod
from ...Runtime.Progress import report_progress
from .upstream.ts_benchmark.baselines.tods.third_party.detection_algorithm.core.PCA import PCA as UpstreamPCA


class PCA(BaseMethod):
    """Windowed PCA anomaly detector with the official TAB defaults."""

    def __init__(self, params):
        super().__init__()
        params = dict(params or {})
        self.window_size = int(params.get("window_size", 10))
        self.step_size = int(params.get("step_size", 1))
        self.contamination = float(params.get("contamination", 0.1))
        self.n_components = self._none_if_all(params.get("n_components", None))
        self.n_selected_components = self._none_if_all(
            params.get("n_selected_components", None)
        )
        self.copy = bool(params.get("copy", True))
        self.whiten = bool(params.get("whiten", True))
        self.svd_solver = params.get("svd_solver", "auto")
        self.tol = float(params.get("tol", 0.0))
        self.iterated_power = params.get("iterated_power", "auto")
        self.random_state = self._none_if_all(params.get("random_state", None))
        self.weighted = bool(params.get("weighted", True))
        self.standardization = bool(params.get("standardization", True))
        if self.window_size < 1 or self.step_size < 1:
            raise ValueError("window_size and step_size must be positive")
        if self.step_size != 1:
            raise ValueError("PCA score alignment requires the official step_size=1")
        self.model = None
        self._anomaly_score = None
        self._channels = None

    @staticmethod
    def _none_if_all(value):
        return None if value in (None, "all", "none") else value

    @staticmethod
    def _array(values):
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("PCA expects a numeric (time,) or (time, channels) array")
        if not np.isfinite(values).all():
            raise ValueError("PCA requires finite input values")
        return np.ascontiguousarray(values)

    def _new_model(self):
        return UpstreamPCA(
            window_size=self.window_size,
            step_size=self.step_size,
            contamination=self.contamination,
            n_components=self.n_components,
            n_selected_components=self.n_selected_components,
            copy=self.copy,
            whiten=self.whiten,
            svd_solver=self.svd_solver,
            tol=self.tol,
            iterated_power=self.iterated_power,
            random_state=self.random_state,
            weighted=self.weighted,
            standardization=self.standardization,
        )

    def train_valid_phase(self, tsTrain):
        train = self._array(tsTrain.train)
        if len(train) < self.window_size:
            raise ValueError(
                f"PCA requires at least window_size={self.window_size} training points"
            )
        self._channels = train.shape[1]
        self.model = self._new_model()
        self._anomaly_score = None
        # UpstreamPCA.fit has no callback and performs all window extraction and
        # fitting internally, so expose its complete named operation as one unit.
        report_progress("fit", unit="operation", completed=0, total=1, device="cpu")
        self.model.fit(train)
        report_progress("fit", unit="operation", completed=1, total=1, device="cpu")

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("PCA must be trained before scoring")
        test = self._array(tsData.test)
        if test.shape[1] != self._channels:
            raise ValueError("PCA train and test channel counts must match")
        if len(test) < self.window_size:
            raise ValueError(
                f"PCA requires at least window_size={self.window_size} test points"
            )
        report_progress("score", unit="operation", completed=0, total=1, device="cpu")
        raw_scores, left, right = self.model.decision_function(test)
        report_progress("score", unit="operation", completed=1, total=1, device="cpu")

        # The upstream score for [left, right) belongs to its right endpoint.
        # With step=1, the first window score is also the defined prefix value.
        scores = np.empty(len(test), dtype=float)
        scores[: self.window_size - 1] = raw_scores[0]
        scores[right - 1] = np.asarray(raw_scores, dtype=float).reshape(-1)
        report_progress("align_scores", unit="operation", completed=0, total=1, device="cpu")
        self._anomaly_score = scores
        report_progress("align_scores", unit="operation", completed=1, total=1, device="cpu")

    def anomaly_score(self) -> np.ndarray:
        if self._anomaly_score is None:
            raise RuntimeError("test_phase must be called before anomaly_score")
        return self._anomaly_score
