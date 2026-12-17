"""EasyTSAD adapter for TAB's PyOD LODA point detector.

PyOD exposes no progress callback for fit or decision_function. Progress therefore
counts each completed whole call, bounded by 0/1 and 1/1 events under the named
pyod_loda_fit and pyod_loda_decision_function steps. There are no adapter batches
or training epochs; internal projection iterations are opaque to this adapter.
"""

import numpy as np
from pyod.models.loda import LODA as PyODLODA

from .. import BaseMethod
from ...Runtime.Progress import report_progress


def _rows(values):
    """Keep time on the first axis and channels on the second."""
    values = np.asarray(values)
    if values.ndim == 1:
        return values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError("LODA expects a one- or two-dimensional time series")
    return values


class LODA(BaseMethod):
    def __init__(self, params):
        self.model = PyODLODA(
            n_bins=params.get("n_bins", 10),
            n_random_cuts=params.get("n_random_cuts", 100),
            contamination=params.get("contamination", 0.1),
        )
        self.seed = params.get("seed", 2021)
        self._score = None

    def train_valid_phase(self, tsTrain):
        train = _rows(tsTrain.train)
        self._score = None
        # TAB seeds NumPy before the detector fit. Preserve the caller's RNG state.
        state = np.random.get_state()
        try:
            np.random.seed(self.seed)
            # Begin callback-free PyOD LODA.fit; count only after successful return.
            report_progress("pyod_loda_fit", unit="call", completed=0, total=1, device="cpu")
            self.model.fit(train)
            report_progress("pyod_loda_fit", unit="call", completed=1, total=1, device="cpu")
            # End callback-free PyOD LODA.fit.
        finally:
            np.random.set_state(state)

    def test_phase(self, tsData):
        test = _rows(tsData.test)
        self._score = None
        # Begin callback-free PyOD LODA.decision_function on all test rows.
        report_progress("pyod_loda_decision_function", unit="call", completed=0, total=1, device="cpu")
        self._score = np.asarray(self.model.decision_function(test)).reshape(-1)
        report_progress("pyod_loda_decision_function", unit="call", completed=1, total=1, device="cpu")
        # End callback-free PyOD LODA.decision_function; scores retain row order.

    def anomaly_score(self):
        return self._score
