"""EasyTSAD adapter for the documented scikit-learn KNN estimator."""

import math

import numpy as np
from sklearn.neighbors import NearestNeighbors

from ...Runtime.Progress import progress_iter, report_progress
from .. import BaseMethod


class KNN(BaseMethod):
    """Distance to the kth nearest training window as an anomaly score."""

    _QUERY_BATCH_SIZE = 1024

    def __init__(self, params: dict) -> None:
        super().__init__()
        self.n_neighbors = int(params.get("n_neighbors", 5))
        self.window_size = int(params.get("window_size", 1))
        self.stride = int(params.get("stride", 1))
        if self.n_neighbors < 1:
            raise ValueError("n_neighbors must be positive")
        if self.window_size < 1:
            raise ValueError("window_size must be positive")
        if self.stride < 1:
            raise ValueError("stride must be positive")

        self.neighbors = NearestNeighbors(
            n_neighbors=self.n_neighbors,
            algorithm=params.get("algorithm", "auto"),
            leaf_size=int(params.get("leaf_size", 30)),
            metric=params.get("metric", "minkowski"),
            p=int(params.get("p", 2)),
        )
        self.__anomaly_score = None

    @staticmethod
    def _as_time_channels(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("expected time series with shape [time] or [time, channels]")
        if not np.isfinite(values).all():
            raise ValueError("KNN requires finite input values")
        return values

    def _windows(self, values: np.ndarray) -> np.ndarray:
        values = self._as_time_channels(values)
        n_windows = (len(values) - self.window_size) // self.stride + 1
        if n_windows <= 0:
            return np.empty((0, self.window_size * values.shape[1]), dtype=values.dtype)
        windows = np.asarray(
            [
                values[start : start + self.window_size].reshape(-1)
                for start in range(0, len(values) - self.window_size + 1, self.stride)
            ]
        )
        return windows

    def train_valid_phase(self, tsTrain):
        """Fit on training windows only; validation and labels are deliberately unused."""
        train_windows = self._windows(tsTrain.train)
        if len(train_windows) < self.n_neighbors:
            raise ValueError(
                "KNN requires at least n_neighbors training windows "
                f"({self.n_neighbors}), got {len(train_windows)}"
            )

        report_progress("fit_start", unit="call", completed=0, total=1, device="cpu")
        self.neighbors.fit(train_windows)
        report_progress("fit_complete", unit="call", completed=1, total=1, device="cpu")

    def test_phase(self, tsData):
        """Query test windows and align each kth-neighbor distance to its endpoint."""
        test_windows = self._windows(tsData.test)
        total = len(test_windows)
        if total == 0:
            self.__anomaly_score = np.empty(0, dtype=float)
            return

        n_batches = math.ceil(total / self._QUERY_BATCH_SIZE)
        scores = []
        report_progress("score_start", unit="call", completed=0, total=1, device="cpu")
        batches = range(n_batches)
        for batch in progress_iter(
            batches,
            "score",
            unit="batch",
            total=n_batches,
            device="cpu",
        ):
            start = batch * self._QUERY_BATCH_SIZE
            stop = min(start + self._QUERY_BATCH_SIZE, total)
            report_progress("kneighbors_start", unit="call", completed=batch, total=n_batches, device="cpu")
            distances, _ = self.neighbors.kneighbors(
                test_windows[start:stop],
                n_neighbors=self.n_neighbors,
                return_distance=True,
            )
            report_progress("kneighbors_complete", unit="call", completed=batch + 1, total=n_batches, device="cpu")
            scores.append(distances[:, self.n_neighbors - 1])
        report_progress("score_complete", unit="call", completed=1, total=1, device="cpu")

        window_scores = np.concatenate(scores).astype(float, copy=False)
        # With the effective W=1/stride=1 defaults this is one score per test point.
        # For larger windows, the source-defined alignment is the right endpoint;
        # leading positions have no source-defined score and are omitted.
        self.__anomaly_score = window_scores

    def anomaly_score(self) -> np.ndarray:
        if self.__anomaly_score is None:
            raise RuntimeError("test_phase must be called before anomaly_score")
        return self.__anomaly_score
