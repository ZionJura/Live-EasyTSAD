"""EasyTSAD integration of the official CoAD freq_tf_v2 model."""
import importlib
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _upstream():
    """Load upstream's absolute model/toolkit imports without retaining aliases."""
    root = str(Path(__file__).resolve().parent / "upstream")
    saved = {k: v for k, v in sys.modules.items()
             if k == "model" or k.startswith("model.") or k == "toolkit" or k.startswith("toolkit.")}
    for key in saved:
        del sys.modules[key]
    sys.path.insert(0, root)
    try:
        model = importlib.import_module("model.patch_soft_mask")
        utils = importlib.import_module("toolkit.utils")
        return model.PatchFrequencyMask, utils
    finally:
        sys.path.remove(root)
        for key in list(sys.modules):
            if key == "model" or key.startswith("model.") or key == "toolkit" or key.startswith("toolkit."):
                del sys.modules[key]
        sys.modules.update(saved)


def _array(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] != 1:
        raise ValueError("CoAD's EasyTSAD adapter expects a univariate time series")
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("CoAD requires a nonempty finite time series")
    return x


class CoAD(BaseMethod):
    def __init__(self, params):
        self.params = params
        self.patch = int(params.get("patch_size", 8))
        self.batch = int(params.get("batch_size", 128))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.score = None
        self.model = None

    def _windows(self, data, stride):
        # Upstream's converter pads to the stride grid, but needs at least one window.
        extra = max(0, self.window - len(data))
        if extra:
            data = np.pad(data, ((extra, 0), (0, 0)))
        converter = self.utils.SequenceWindowConversion(self.window, min(stride, self.window))
        windows = converter.sequence_to_windows(data)
        return windows, converter, extra

    def _predict(self, data, step):
        windows, converter, extra = self._windows(data, self.period)
        loader = DataLoader(TensorDataset(torch.from_numpy(windows)), batch_size=2 * self.batch, shuffle=False)
        probabilities, reconstructions = [], []
        self.model.eval()
        with torch.no_grad():
            for (batch,) in progress_iter(loader, step, unit="batch", total=len(loader), device=self.device):
                batch = batch.to(self.device)
                score, recon = self.model.predict(batch)
                probabilities.append(score.cpu().numpy())
                reconstructions.append(recon.cpu().numpy())
        probability = converter.windows_to_sequence(np.concatenate(probabilities))
        reconstruction = converter.windows_to_sequence(np.concatenate(reconstructions))
        return probability[extra:], reconstruction[extra:]

    def train_valid_phase(self, tsTrain):
        model_class, self.utils = _upstream()
        seed = int(self.params.get("seed", 46))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        raw = _array(tsTrain.train)
        if len(raw) < self.patch:
            raise ValueError("CoAD training series must contain at least one patch")
        self.minimum = raw.min(axis=0)
        self.scale = raw.max(axis=0) - self.minimum
        self.scale[self.scale == 0] = 1.0
        train = (raw - self.minimum) / self.scale
        report_progress("estimate_period")
        try:
            period = min(self.utils.find_length_rank(raw[:, 0], rank=1), self.utils.find_period(raw[:, 0]))
            period = int(period)
        except (ValueError, OverflowError, ZeroDivisionError):
            period = 125
        period = max(1, min(period, len(train)))
        multiple = min(int(self.params.get("window_multiple", 4)), len(train) // period)
        self.window = max(self.patch, (period * multiple // self.patch) * self.patch)
        self.period = min(period, self.window)
        n = len(train)
        stride = 2 if n < 1000 else 6 if n < 10000 else 10 if n < 60000 else self.patch if n < 100000 else self.period
        windows, _, _ = self._windows(train, stride)
        loader = DataLoader(TensorDataset(torch.from_numpy(windows)), batch_size=self.batch, shuffle=True)
        self.model = model_class(patch_size=self.patch,
                                 expansion_ratio=int(self.params.get("expansion_ratio", 3)),
                                 num_layers=int(self.params.get("num_layers", 2)),
                                 n_fft=int(self.params.get("n_fft", 4)), patch_num=None,
                                 recon_mode="soft", detect_mode="freq_time_v2",
                                 omega=float(self.params.get("omega", 10))).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.params.get("learning_rate", 0.002)))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.99)
        scaler = torch.cuda.amp.GradScaler(enabled=self.device.type == "cuda")
        epochs = int(self.params.get("epochs", 300))
        report_progress("fit call started", unit="epoch", completed=0, total=epochs, device=self.device, epoch=0, epochs=epochs)
        for epoch in range(1, epochs + 1):
            self.model.train()
            for (batch,) in progress_iter(loader, "fit", unit="batch", total=len(loader), device=self.device, epoch=epoch, epochs=epochs):
                batch = batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, enabled=self.device.type == "cuda", dtype=torch.float16):
                    loss, _, _ = self.model(batch, subsequence_length=self.period)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()
            report_progress("fit call started", unit="epoch", completed=epoch, total=epochs, device=self.device, epoch=epoch, epochs=epochs)
        report_progress("fit call completed", unit="epoch", completed=epochs, total=epochs, device=self.device, epoch=epochs, epochs=epochs)
        self.train_data = train
        report_progress("calibration scoring started", device=self.device)
        self.train_probability, self.train_reconstruction = self._predict(train, "calibrate")
        report_progress("calibration scoring completed", device=self.device)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("CoAD must be trained before inference")
        test = (_array(tsData.test) - self.minimum) / self.scale
        report_progress("score call started", device=self.device)
        probability, reconstruction = self._predict(test, "predict")
        def score(train_diff, test_diff):
            centered = test_diff - train_diff.mean(axis=0)
            value = np.sqrt(np.mean(centered ** 2, axis=1))
            width = min(self.period, len(value))
            value = np.convolve(value, np.ones(width) / width, mode="same")
            value[:self.period] = 0
            return value
        classification = score(np.abs(self.train_probability), np.abs(probability))
        reconstruction_score = score(np.abs(self.train_data - self.train_reconstruction), np.abs(test - reconstruction))
        self.score = (classification + reconstruction_score) / 2
        report_progress("score call completed", device=self.device)

    def anomaly_score(self):
        return self.score
