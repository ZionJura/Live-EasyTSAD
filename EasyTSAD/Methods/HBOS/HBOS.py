"""EasyTSAD adapter for TAB's PyOD-backed HBOS detector."""

import numpy as np
from pyod.models.hbos import HBOS as PyODHBOS

from .. import BaseMethod
from ...Runtime.Progress import report_progress


def _rows(values):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("HBOS expects a time-by-feature array")
    return values


class HBOS(BaseMethod):
    def __init__(self, params: dict) -> None:
        super().__init__()
        self.model = PyODHBOS(
            n_bins=params.get("n_bins", 10),
            alpha=params.get("alpha", 0.1),
            tol=params.get("tol", 0.1),
            contamination=params.get("contamination", 0.1),
        )
        self._score = None
        self._n_features = None

    def train_valid_phase(self, tsTrain):
        train = _rows(tsTrain.train)
        self._score = None
        self._n_features = None
        # PyOD fit is a single call with no progress callback or epoch loop.
        report_progress("hbos_fit", unit="call", completed=0, total=1, device="cpu")
        self.model.fit(train)
        self._n_features = train.shape[1]
        report_progress("hbos_fit", unit="call", completed=1, total=1, device="cpu")

    def test_phase(self, tsData):
        test = _rows(tsData.test)
        self._score = None
        if self._n_features is None:
            raise RuntimeError("HBOS must be fitted before scoring")
        if test.shape[1] != self._n_features:
            raise ValueError("HBOS train and test feature counts must match")
        # PyOD decision_function is a single call with no progress callback.
        report_progress("hbos_decision_function", unit="call", completed=0, total=1, device="cpu")
        scores = np.asarray(self.model.decision_function(test)).reshape(-1)
        report_progress("hbos_decision_function", unit="call", completed=1, total=1, device="cpu")
        if scores.shape != (len(test),):
            raise ValueError("HBOS must return one score per input row")
        self._score = scores

    def anomaly_score(self) -> np.ndarray:
        return self._score
