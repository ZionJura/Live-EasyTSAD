"""EasyTSAD adapter for the upstream adaptive Torsk echo state network."""
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress

# Upstream imports its own modules by the top-level name ``torsk``.
_UPSTREAM = str(Path(__file__).resolve().parent / "upstream")
if _UPSTREAM not in sys.path:
    sys.path.insert(0, _UPSTREAM)

import torsk
from torsk.anomaly import sliding_score
from torsk.imed import imed_metric, metric_matrix
from torsk.models.numpy_esn import NumpyESN


class Torsk(BaseMethod):
    def __init__(self, params):
        self.options = deepcopy(dict(params))
        self.length = int(self.options.get("train_length", 2200))
        self.transient = int(self.options.get("transient_length", 200))
        self.horizon = int(self.options.get("valid_pred_length", 50))
        self.large = int(self.options.get("large_window", 100))
        self.small = int(self.options.get("small_window", 10))
        if self.length <= self.transient or self.transient < 0:
            raise ValueError("train_length must exceed a nonnegative transient_length")
        if self.horizon < 1 or self.horizon > int(self.options.get("pred_length", 500)):
            raise ValueError("valid_pred_length must be between 1 and pred_length")
        if self.small < 1 or self.large < 2:
            raise ValueError("small_window must be positive and large_window at least 2")
        if self.options.get("backend", "numpy") != "numpy":
            raise ValueError("The Torsk adapter supports the reference NumPy backend")
        self.scores = None
        self.model = None

    @staticmethod
    def _images(values, channels=None):
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2 or array.shape[1] == 0:
            raise ValueError("Torsk expects a time series of shape (time,) or (time, channels)")
        if channels is not None and array.shape[1] != channels:
            raise ValueError("Torsk channel count differs from training")
        if not np.isfinite(array).all():
            raise ValueError("Torsk requires finite input values")
        return array[:, None, :]

    def _scale(self, values):
        return 2.0 * (values - self.minimum) / self.span - 1.0

    def _fit(self, inputs, targets):
        # These upstream calls have no progress callback; name each boundary.
        report_progress("Torsk reservoir state generation", device="cpu")
        _, states = self.model.forward(inputs, states_only=True)
        report_progress("Torsk output weight fitting", device="cpu")
        self.model.optimize(inputs[self.transient:], states[self.transient:],
                            targets[self.transient:])
        return states

    def train_valid_phase(self, tsTrain):
        train = self._images(tsTrain.train)
        if len(train) == 0:
            raise ValueError("Torsk requires nonempty training data")
        self.channels = train.shape[2]
        self.minimum = float(train.min())
        self.span = float(train.max() - self.minimum) or 1.0
        valid = getattr(tsTrain, "valid", None)
        # TSData defaults valid to the training array itself.
        if valid is None or valid is tsTrain.train or np.shares_memory(np.asarray(valid), np.asarray(tsTrain.train)):
            history = train
        else:
            history = np.concatenate((train, self._images(valid, self.channels)), axis=0)
        self.history = self._scale(history)
        required = self.length + self.horizon + max(self.large, self.large // 10 + 1, 2)
        if len(self.history) < required:
            raise ValueError(f"Torsk needs at least {required} training/history observations; got {len(self.history)}")
        defaults = dict(input_map_specs=[{"type": "random_weights", "size": [1000], "input_scale": 1.0}],
                        spectral_radius=1.5, density=0.05, reservoir_representation="dense",
                        train_length=2200, pred_length=500, transient_length=200,
                        train_method="pinv_svd", tikhonov_beta=2.0, imed_loss=False,
                        backend="numpy", dtype="float64", debug=False, timing_depth=4)
        defaults.update(self.options)
        defaults["input_shape"] = [1, self.channels]
        params = torsk.Params()
        params.update(defaults)
        # Restore the global RNG so initialization does not alter other methods.
        rng_state = np.random.get_state()
        try:
            np.random.seed(int(self.options.get("seed", 0)))
            report_progress("Torsk reservoir initialization", device="cpu")
            self.model = NumpyESN(params)
        finally:
            np.random.set_state(rng_state)
        self.metric = metric_matrix((1, self.channels))
        self._fit(self.history[-self.length-1:-1], self.history[-self.length:])
        self.scores = None

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("Torsk must be trained before scoring")
        test = self._images(tsData.test, self.channels)
        if len(test) == 0:
            self.scores = np.empty(0, dtype=float)
            return
        series = np.concatenate((self.history, self._scale(test)), axis=0)
        history_count = max(self.large, self.large // 10 + 1, 2)
        first_end = len(self.history) - history_count
        ends = range(first_end, len(series))
        errors = np.empty(len(ends), dtype=float)
        for index in progress_iter(range(len(ends)), "Torsk adaptive forecasts", unit="forecast", total=len(ends), device="cpu"):
            end = ends[index]
            start = end - self.horizon - self.length
            inputs = series[start:start + self.length]
            targets = series[start + 1:start + self.length + 1]
            actual = series[end - self.horizon + 1:end + 1]
            states = self._fit(inputs, targets)
            report_progress("Torsk free-running prediction", device="cpu")
            outputs, _ = self.model.predict(targets[-1], states[-1], nr_predictions=self.horizon)
            report_progress("Torsk forecast IMED scoring", device="cpu")
            errors[index] = np.mean(imed_metric(np.asarray(outputs), actual, G=self.metric))
            if not np.isfinite(errors[index]):
                raise FloatingPointError("Torsk produced nonfinite forecast errors")
        report_progress("Torsk sliding normality scoring", device="cpu")
        normality, _, _, _ = sliding_score(errors, self.small, self.large)
        self.scores = 1.0 - normality[history_count:]
        if not np.isfinite(self.scores).all():
            raise FloatingPointError("Torsk produced nonfinite anomaly scores")

    def anomaly_score(self):
        return self.scores
