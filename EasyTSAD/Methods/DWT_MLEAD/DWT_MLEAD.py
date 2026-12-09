"""EasyTSAD adapter for the upstream DWT-MLEAD detector."""

from __future__ import annotations

import numpy as np

from .. import BaseMethod
from ...Runtime.Progress import report_progress
from .upstream.dwt_mlead.dwt_mlead import DWT_MLEAD as _UpstreamDWTMLEAD


class DWT_MLEAD(BaseMethod):
    """Unsupervised univariate DWT-MLEAD point anomaly scorer."""

    def __init__(self, params):
        self.params = params or {}
        self.start_level = int(self.params.get("start_level", 3))
        self.quantile_epsilon = float(self.params.get("quantile_epsilon", 0.01))
        self.random_state = int(self.params.get("random_state", 42))
        self.quantile_boundary_type = self.params.get("quantile_boundary_type", "percentile")
        self.track_coefs = bool(self.params.get("track_coefs", False))
        self.scores = None
        self.detector = None

        if self.start_level < 0:
            raise ValueError("DWT_MLEAD start_level must be nonnegative")
        if not 0 < self.quantile_epsilon <= 1:
            raise ValueError("DWT_MLEAD quantile_epsilon must be in (0, 1]")
        if self.quantile_boundary_type != "percentile":
            raise ValueError("DWT_MLEAD supports the upstream percentile boundary only")

    @staticmethod
    def _univariate(values, name):
        array = np.asarray(values)
        if array.ndim == 2:
            if array.shape[1] != 1:
                raise ValueError(f"DWT_MLEAD supports UTS or [T, 1], got {name} shape {array.shape}")
            array = array[:, 0]
        elif array.ndim != 1:
            raise ValueError(f"DWT_MLEAD requires a one-dimensional {name} series, got shape {array.shape}")
        if array.size == 0:
            raise ValueError(f"DWT_MLEAD requires a nonempty {name} series")
        array = np.asarray(array, dtype=float)
        if not np.isfinite(array).all():
            raise ValueError(f"DWT_MLEAD {name} contains nonfinite values")
        return array

    def train_valid_phase(self, tsTrain):
        # The official entrypoint has no training or persisted state.
        report_progress("training skipped: DWT-MLEAD is unsupervised", device="cpu")

    def test_phase(self, tsData):
        data = self._univariate(tsData.test, "test")
        padded_length = 1 << int(np.ceil(np.log2(len(data))))
        max_level = int(np.log2(padded_length))
        if max_level <= self.start_level:
            raise ValueError(
                f"DWT_MLEAD test series is too short for start_level={self.start_level}; "
                f"needs at least {1 << (self.start_level + 1)} points"
            )
        np.random.seed(self.random_state)
        total = self._progress_total(data)
        report_progress("DWT-MLEAD scoring", unit="coefficient pass", completed=0,
                        total=total, device="cpu")
        report_progress("DWT-MLEAD detect() start; fit and score coefficient windows",
                        device="cpu")
        self.detector = _UpstreamDWTMLEAD(
            data,
            start_level=self.start_level,
            quantile_boundary_type=self.quantile_boundary_type,
            quantile_epsilon=self.quantile_epsilon,
            track_coefs=self.track_coefs,
        )
        self.detector.progress_callback = self._progress_callback
        self.scores = np.asarray(self.detector.detect(), dtype=float)
        report_progress("DWT-MLEAD detect() complete", device="cpu")

    def _progress_total(self, data):
        padded_length = 1 << int(np.ceil(np.log2(len(data))))
        max_level = int(np.log2(padded_length))
        return max(0, 2 * (max_level - 1 - self.start_level))

    def _progress_callback(self, event, level, completed, total):
        report_progress(event, unit="coefficient pass", completed=completed,
                        total=total, device="cpu")

    def anomaly_score(self) -> np.ndarray:
        if self.scores is None:
            raise RuntimeError("DWT_MLEAD test_phase must run before anomaly_score")
        return self.scores


__all__ = ["DWT_MLEAD"]
