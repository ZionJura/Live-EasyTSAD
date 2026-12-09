"""EasyTSAD adapter for the official transductive IDK squared detector."""

import numpy as np

from .. import BaseMethod
from ...Runtime.Progress import report_progress
from .upstream.IDK.TS.IDK_T import IDK_T


class IDK_TS(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.t = int(params.get("t", 100))
        self.psi1 = int(params.get("psi1", 16))
        self.psi2 = int(params.get("psi2", 2))
        self.width = int(params.get("width", 300))
        if min(self.t, self.psi1, self.psi2, self.width) < 1:
            raise ValueError("t, psi1, psi2 and width must all be positive")
        self.__anomaly_score = None

    def train_valid_phase(self, tsTrain):
        # Both mappings are built from the scored series by the upstream method.
        pass

    def test_phase(self, tsData):
        self.__anomaly_score = None
        X = np.asarray(tsData.test, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("IDK_TS expects a time-by-channel test array")
        n = X.shape[0]
        if n == 0:
            raise ValueError("IDK_TS requires a nonempty test series")
        if not np.isfinite(X).all():
            raise ValueError("IDK_TS requires finite input values")
        padding = (-n) % self.width
        padded_n = n + padding
        if self.psi1 > padded_n or self.psi2 > padded_n // self.width:
            raise ValueError("IDK_TS requires enough points and complete windows for width, psi1 and psi2")
        if padding:
            X = np.concatenate((X, np.repeat(X[-1:, :], padding, axis=0)), axis=0)
        report_progress("IDK_T scoring", device="cpu")
        similarity = IDK_T(X, self.psi1, self.width, self.psi2, t=self.t)
        report_progress("IDK_T scoring complete", device="cpu")
        self.__anomaly_score = np.repeat(-np.asarray(similarity), self.width)[:n]

    def anomaly_score(self):
        return self.__anomaly_score
