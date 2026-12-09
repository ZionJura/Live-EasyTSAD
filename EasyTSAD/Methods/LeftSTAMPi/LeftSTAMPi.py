"""EasyTSAD adapter for TAB's streaming left matrix-profile baseline."""
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from stumpy import stumpi

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _series(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"LeftSTAMPi requires a nonempty univariate {name} series")
    if not np.isfinite(values).all():
        raise ValueError(f"LeftSTAMPi requires finite {name} values")
    return values


class LeftSTAMPi(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.window_size = int(params.get("window_size", 50))
        self.n_init_train = int(params.get("n_init_train", 100))
        if self.window_size < 3 or self.n_init_train < 3:
            raise ValueError("LeftSTAMPi window_size and n_init_train must be at least 3")
        self._train = None
        self._score = None

    def train_valid_phase(self, tsTrain):
        # The upstream detect_fit only stores the training data.
        self._train = _series(tsTrain.train, "training").copy()
        self._score = None

    def test_phase(self, tsData):
        self._score = None
        if self._train is None:
            raise RuntimeError("LeftSTAMPi must be fitted before scoring")
        test = _series(tsData.test, "test")
        m = min(self.n_init_train, self.window_size)
        warmup = self._train[-(self.n_init_train + self.window_size):]
        if len(warmup) < m + 1:
            raise ValueError("LeftSTAMPi requires more training points than the effective window size")

        # STUMPY's initialization computes a matrix profile without a callback.
        report_progress("initialize_stumpi", unit="call", completed=0, total=1, device="cpu")
        stream = stumpi(warmup, m=m)
        report_progress("initialize_stumpi", unit="call", completed=1, total=1, device="cpu")
        distances = np.empty(len(test), dtype=np.float64)
        for i in progress_iter(range(len(test)), "score_stream", unit="point", total=len(test), device="cpu"):
            stream.update(test[i])
            distances[i] = stream.left_P_[-1]
            if not np.isfinite(distances[i]):
                raise ValueError("LeftSTAMPi produced a nonfinite left profile; increase the training history")

        # Match upstream's transductive min-max scaling over test profile distances.
        report_progress("scale_test_scores", unit="call", completed=0, total=1, device="cpu")
        self._score = MinMaxScaler().fit_transform(distances.reshape(-1, 1)).reshape(-1)
        report_progress("scale_test_scores", unit="call", completed=1, total=1, device="cpu")

    def anomaly_score(self):
        return self._score
