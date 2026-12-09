"""EasyTSAD adapter for the documented PyOD CBLOF estimator."""

import numpy as np
from pyod.models.cblof import CBLOF as _PyODCBLOF

from .. import BaseMethod
from ...Runtime.Progress import report_progress


class CBLOF(BaseMethod):
    """Pointwise CBLOF detector for univariate and multivariate time series.

    Each timestamp is one numeric observation.  PyOD fits one detector on the
    training rows and returns one decision score for every test row.
    """

    def __init__(self, params):
        params = dict(params or {})
        random_state = params.get("random_state", None)
        if random_state == "None":
            random_state = None

        self._detector_params = {
            "n_clusters": int(params.get("n_clusters", 8)),
            "contamination": float(params.get("contamination", 0.1)),
            "alpha": float(params.get("alpha", 0.9)),
            "beta": float(params.get("beta", 5)),
            "use_weights": bool(params.get("use_weights", False)),
            "check_estimator": bool(params.get("check_estimator", False)),
            "random_state": random_state,
        }
        self.detector = None
        self._scores = None
        self._n_features = None

    @staticmethod
    def _as_observations(values, name):
        array = np.asarray(values)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2 or array.shape[1] == 0:
            raise ValueError(f"{name} must have shape (time,) or (time, channels)")
        if array.shape[0] == 0:
            raise ValueError(f"{name} must contain at least one observation")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain only finite numeric values")
        return array

    def train_valid_phase(self, tsTrain):
        x_train = self._as_observations(tsTrain.train, "tsTrain.train")
        self._n_features = x_train.shape[1]
        self.detector = _PyODCBLOF(**self._detector_params)
        self._scores = None

        # PyOD performs one opaque clustering fit; these events name its
        # boundaries and report the single completed fitting call.
        report_progress("fit_start", unit="call", completed=0, total=1)
        self.detector.fit(x_train)
        report_progress("fit_complete", unit="call", completed=1, total=1)

    def test_phase(self, tsData):
        if self.detector is None:
            raise RuntimeError("train_valid_phase must run before test_phase")
        x_test = self._as_observations(tsData.test, "tsData.test")
        if x_test.shape[1] != self._n_features:
            raise ValueError(
                "test channel count differs from the channel count used for fitting"
            )

        # decision_function is the documented PyOD scoring call.  It returns
        # higher values for more anomalous observations and preserves row order.
        report_progress("score_start", unit="call", completed=0, total=1)
        scores = self.detector.decision_function(x_test)
        self._scores = np.asarray(scores, dtype=float).reshape(-1)
        report_progress("score_complete", unit="call", completed=1, total=1)
        if self._scores.shape[0] != x_test.shape[0]:
            raise RuntimeError("CBLOF returned a score count different from test length")

    def anomaly_score(self):
        if self._scores is None:
            raise RuntimeError("test_phase must run before anomaly_score")
        return self._scores
