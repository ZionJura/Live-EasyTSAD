"""EasyTSAD adapter for the official CoInception anomaly detector."""
import sys
from pathlib import Path

import numpy as np

from .. import BaseMethod
from ...Runtime.Progress import report_progress

_UPSTREAM = Path(__file__).with_name("upstream")
if str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))
from modules.coinception import CoInception as _CoInception  # noqa: E402


class CoInception(BaseMethod):
    """Official CoInception normal anomaly path adapted to TSData."""

    def __init__(self, params: dict):
        super().__init__()
        self.params = dict(params)
        self.model = None
        self._score = np.empty(0, dtype=np.float64)
        self._device = self.params.get("device", "cuda" if _cuda_available() else "cpu")

    def _make_model(self, length):
        return _CoInception(
            input_len=length, input_dims=1,
            output_dims=int(self.params.get("output_dims", 320)),
            hidden_dims=int(self.params.get("hidden_dims", 64)),
            depth=int(self.params.get("depth", 3)), device=self._device,
            lr=float(self.params.get("lr", 0.001)),
            batch_size=int(self.params.get("batch_size", 8)),
            max_train_length=int(self.params.get("max_train_length", 3000)),
            temporal_unit=int(self.params.get("temporal_unit", 0)),
            after_iter_callback=self._after_iter,
            after_epoch_callback=self._after_epoch,
        )

    def _after_iter(self, model, loss):
        report_progress("fit", unit="iteration", completed=int(model.n_iters),
                        total=self._training_budget(model), device=self._device,
                        epoch=int(model.n_epochs) + 1,
                        epochs=self.params.get("n_epochs"))

    def _after_epoch(self, model, loss):
        epoch = int(model.n_epochs) + 1
        report_progress("fit", unit="epoch", completed=epoch,
                        total=self.params.get("n_epochs"), device=self._device,
                        epoch=epoch, epochs=self.params.get("n_epochs"))

    def _training_budget(self, model):
        if self.params.get("n_iters") is not None:
            return int(self.params["n_iters"])
        if self.params.get("n_epochs") is not None:
            return None
        return 200 if self._fit_size <= 100000 else 600

    @staticmethod
    def _series(values, name):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"CoInception {name} must be a non-empty univariate series")
        if not np.isfinite(values).all():
            raise ValueError(f"CoInception {name} must contain finite values")
        return values

    @staticmethod
    def _stats(train):
        mean = float(np.mean(train))
        scale = float(np.std(train))
        return mean, scale if np.isfinite(scale) and scale != 0 else 1.0

    def _fit_arrays(self, arrays):
        normalized = []
        for values in arrays:
            mean, scale = self._stats(values)
            normalized.append((values - mean) / scale)
        longest = max(len(x) for x in normalized)
        padded = np.full((len(normalized), longest, 1), np.nan, dtype=np.float64)
        for i, values in enumerate(normalized):
            padded[i, :len(values), 0] = values
        return padded

    def _fit(self, arrays):
        train = self._fit_arrays(arrays)
        self._fit_size = int(train.size)
        self.model = self._make_model(train.shape[1])
        budget = self._training_budget(self.model)
        report_progress("fit_start", unit="iteration", completed=0, total=budget,
                        device=self._device, epochs=self.params.get("n_epochs"))
        self.model.fit(train, n_epochs=self.params.get("n_epochs"),
                       n_iters=self.params.get("n_iters"), verbose=False)
        report_progress("fit_complete", unit="iteration",
                        completed=int(self.model.n_iters), total=budget,
                        device=self._device, epochs=self.params.get("n_epochs"))

    def train_valid_phase(self, tsTrain):
        self._score = np.empty(0, dtype=np.float64)
        self._fit([self._series(tsTrain.train, "training data")])

    def train_valid_phase_all_in_one(self, tsTrains):
        self._score = np.empty(0, dtype=np.float64)
        arrays = [self._series(data.train, "training data") for data in tsTrains.values()]
        if not arrays:
            raise ValueError("CoInception requires at least one training series")
        self._fit(arrays)

    def _encode(self, combined, mask, label):
        report_progress(label + "_start", unit="call", device=self._device)
        result = self.model.encode(
            combined.reshape(1, -1, 1), mask=mask, casual=True,
            sliding_length=int(self.params.get("sliding_length", 1)),
            sliding_padding=int(self.params.get("sliding_padding", 200)),
            batch_size=int(self.params.get("inference_batch_size", 256)),
        ).squeeze(0)
        report_progress(label + "_complete", unit="call", device=self._device)
        return np.asarray(result)

    def _score_one(self, train, test):
        mean, scale = self._stats(train)
        train_norm = (train - mean) / scale
        test_norm = (test - mean) / scale
        history = np.concatenate((train_norm, test_norm))
        masked = self._encode(history, "mask_last", "score_masked_encode")
        unmasked = self._encode(history, None, "score_unmasked_encode")
        errors = np.abs(unmasked - masked).sum(axis=1)
        scores = np.zeros(len(test), dtype=np.float64)
        split = len(train)
        window = int(self.params.get("score_moving_average_window", 21))
        for i in range(len(test)):
            j = split + i
            if j < window:
                continue
            mean_error = float(np.mean(errors[j - window:j]))
            if mean_error != 0 and np.isfinite(mean_error):
                value = (errors[j] - mean_error) / mean_error
                scores[i] = value if np.isfinite(value) else 0.0
        return scores

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("CoInception must be fitted before scoring")
        train = self._series(tsData.train, "training data")
        test = self._series(tsData.test, "test data")
        report_progress("score_start", unit="series", completed=0, total=1,
                        device=self._device)
        self._score = self._score_one(train, test)
        report_progress("score", unit="series", completed=1, total=1,
                        device=self._device)
        report_progress("score_complete", unit="series", completed=1, total=1,
                        device=self._device)

    def anomaly_score(self):
        return self._score


def _cuda_available():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False
