"""TAB's sliding-window KMeans baseline using scikit-learn."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.cluster import KMeans as ClusterKMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .. import BaseMethod
from ...Runtime.Progress import report_progress


class KMeans(BaseMethod):
    def __init__(self, params):
        self.window = int(params.get("window_size", 50))
        self.stride = int(params.get("stride", 1))
        self.clusters = int(params.get("k", 20))
        self.seed = int(params.get("seed", 2026))
        if not 1 <= self.stride <= self.window or self.clusters < 1:
            raise ValueError("KMeans requires 1 <= stride <= window_size and k >= 1")
        self.scaler = StandardScaler()
        self._score = None

    @staticmethod
    def _rows(values):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or not len(values) or not values.shape[1]:
            raise ValueError("KMeans expects a nonempty time-by-channel array")
        return values

    def _windows(self, rows):
        return sliding_window_view(rows, self.width, axis=0)[::self.step]

    @staticmethod
    def _features(windows):
        return np.ascontiguousarray(windows.reshape(len(windows), -1))

    def train_valid_phase(self, tsTrain):
        report_progress("kmeans_scaler_fit", unit="call", completed=0, total=1, device="cpu")
        rows = self.scaler.fit_transform(self._rows(tsTrain.train))
        report_progress("kmeans_scaler_fit", unit="call", completed=1, total=1, device="cpu")
        self.width = min(self.window, len(rows))
        self.step = min(self.stride, self.width)
        windows = self._features(self._windows(rows))
        self.model = ClusterKMeans(n_clusters=min(self.clusters, len(windows)), random_state=self.seed, n_init=1)
        report_progress("kmeans_fit", unit="call", completed=0, total=1, device="cpu")
        with threadpool_limits(limits=2):
            self.model.fit(windows)
        report_progress("kmeans_fit", unit="call", completed=1, total=1, device="cpu")

    def test_phase(self, tsData):
        rows = self.scaler.transform(self._rows(tsData.test))
        padding = max(0, self.width - len(rows))
        if padding:
            rows = np.pad(rows, ((padding, 0), (0, 0)), mode="edge")
        windows = self._windows(rows)
        starts = np.arange(len(windows)) * self.step
        ends = starts + self.width
        distances = np.empty(len(windows), dtype=np.float64)
        report_progress("kmeans_score", unit="window", completed=0, total=len(windows), device="cpu")
        with threadpool_limits(limits=2):
            for start in range(0, len(windows), 2048):
                stop = min(start + 2048, len(windows))
                batch = self._features(windows[start:stop])
                nearest = self.model.cluster_centers_[self.model.predict(batch)]
                distances[start:stop] = np.linalg.norm(batch - nearest, axis=1)
                report_progress("kmeans_score", unit="window", completed=stop, total=len(windows), device="cpu")
        # A prefix sum recovers the sum and count of all windows at each timestamp.
        sums = np.zeros(len(rows) + 1)
        counts = np.zeros(len(rows) + 1, dtype=np.int64)
        sums[starts] += distances
        sums[ends] -= distances
        counts[starts] += 1
        counts[ends] -= 1
        sums = sums.cumsum()[:-1]
        counts = counts.cumsum()[:-1]
        self._score = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)[padding:]

    def anomaly_score(self):
        return self._score
