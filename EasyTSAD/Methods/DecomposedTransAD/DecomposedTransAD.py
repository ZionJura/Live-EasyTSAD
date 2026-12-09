"""EasyTSAD adapter for the official DecomposedTransAD FREQ_ATT model."""

import copy
import importlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


_UPSTREAM = Path(__file__).resolve().parent / "upstream"
if str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))
FREQ_ATT = importlib.import_module("model").FREQ_ATT


class DecomposedTransAD(BaseMethod):
    """Train and score the upstream multivariate FREQ_ATT model."""

    def __init__(self, params: dict):
        self.params = params
        self.window_size = int(params.get("window_size", 16))
        self.batch_size = int(params.get("batch_size", 128))
        self.epochs = int(params.get("epochs", 10))
        self.lr = float(params.get("lr", 1e-3))
        self.weight_decay = float(params.get("weight_decay", 0.0))
        self.dropout = float(params.get("dropout", 0.2))
        self.kernel_size = int(params.get("kernel_size", 3))
        self.forecast_n_layers = int(params.get("forecast_n_layers", 1))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self._scores = None
        self._mean = None
        self._std = None
        if self.window_size < 1 or self.batch_size < 1 or self.epochs < 1:
            raise ValueError("window_size, batch_size and epochs must be positive")
        if self.lr <= 0 or self.kernel_size < 1 or self.forecast_n_layers < 1:
            raise ValueError("lr, kernel_size and forecast_n_layers must be positive")

    @staticmethod
    def _array(values, name):
        data = np.asarray(values, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or data.shape[1] == 0:
            raise ValueError(f"{name} must be a time-by-channel numeric array")
        if not np.isfinite(data).all():
            raise ValueError(f"{name} contains non-finite values")
        return data

    def _windows(self, data):
        count = len(data) - self.window_size
        if count <= 0:
            return (
                torch.empty((0, self.window_size, data.shape[1]), dtype=torch.float32),
                torch.empty((0, data.shape[1]), dtype=torch.float32),
            )
        windows = np.stack([data[i:i + self.window_size] for i in range(count)])
        targets = data[self.window_size:]
        return torch.from_numpy(windows), torch.from_numpy(targets)

    def _loader(self, data, shuffle):
        windows, targets = self._windows(data)
        return DataLoader(TensorDataset(windows, targets), batch_size=self.batch_size,
                          shuffle=shuffle), len(windows)

    def _run_loss(self, loader, epoch, training):
        total = len(loader)
        mode = "fit" if training else "validate"
        report_progress(mode, unit="batch", completed=0, total=total,
                        device=self.device, epoch=epoch, epochs=self.epochs)
        total_loss = 0.0
        seen = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for x, target in progress_iter(
                loader, mode, unit="batch", total=total, device=self.device,
                epoch=epoch, epochs=self.epochs
            ):
                x = x.to(self.device)
                target = target.to(self.device)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                prediction, _ = self.model(x)
                loss = torch.mean((prediction - target) ** 2)
                if training:
                    loss.backward()
                    self.optimizer.step()
                size = x.shape[0]
                total_loss += float(loss.detach().cpu()) * size
                seen += size
        report_progress(mode + " complete", unit="batch", completed=total,
                        total=total, device=self.device, epoch=epoch, epochs=self.epochs)
        return total_loss / max(seen, 1)

    def train_valid_phase(self, tsTrain):
        train = self._array(tsTrain.train, "train")
        valid = self._array(tsTrain.valid, "valid")
        if train.shape[1] != valid.shape[1]:
            raise ValueError("train and valid must have the same channel count")
        if len(train) <= self.window_size:
            raise ValueError(f"training data must contain more than {self.window_size} points")

        self._mean = train.mean(axis=0, keepdims=True)
        self._std = train.std(axis=0, keepdims=True)
        self._std = np.where(self._std > 1e-8, self._std, 1.0).astype(np.float32)
        train_scaled = ((train - self._mean) / self._std).astype(np.float32)
        valid_scaled = ((valid - self._mean) / self._std).astype(np.float32)
        train_loader, train_count = self._loader(train_scaled, shuffle=True)
        valid_loader, valid_count = self._loader(valid_scaled, shuffle=False)
        if train_count == 0:
            raise ValueError("no complete training windows are available")

        seed = int(self.params.get("seed", 0))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.model = FREQ_ATT(
            n_features=train.shape[1], window_size=self.window_size,
            out_dim=train.shape[1], kernel_size=self.kernel_size,
            forecast_n_layers=self.forecast_n_layers, dropout=self.dropout,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr,
                                          weight_decay=self.weight_decay)

        report_progress("fit start", device=self.device, epoch=0, epochs=self.epochs)
        best_state = copy.deepcopy(self.model.state_dict())
        best_loss = float("inf")
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            self._run_loss(train_loader, epoch, training=True)
            if valid_count:
                self.model.eval()
                valid_loss = self._run_loss(valid_loader, epoch, training=False)
                if valid_loss < best_loss:
                    best_loss = valid_loss
                    best_state = copy.deepcopy(self.model.state_dict())
            else:
                best_state = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(best_state)
        self.model.eval()
        report_progress("fit complete", device=self.device, epoch=self.epochs,
                        epochs=self.epochs)

    def test_phase(self, tsData):
        if self.model is None or self._mean is None:
            raise RuntimeError("train_valid_phase must be called before test_phase")
        test = self._array(tsData.test, "test")
        if test.shape[1] != self._mean.shape[1]:
            raise ValueError("test channel count does not match training")
        scaled = ((test - self._mean) / self._std).astype(np.float32)
        loader, _ = self._loader(scaled, shuffle=False)
        scores = np.zeros(len(test), dtype=np.float64)
        report_progress("score start", unit="batch", completed=0, total=len(loader),
                        device=self.device)
        with torch.no_grad():
            offset = self.window_size
            for x, target in progress_iter(
                loader, "score_windows", unit="batch", total=len(loader),
                device=self.device
            ):
                prediction, _ = self.model(x.to(self.device))
                batch_scores = torch.mean((prediction - target.to(self.device)) ** 2, dim=1)
                values = batch_scores.detach().cpu().numpy().astype(np.float64)
                scores[offset:offset + len(values)] = values
                offset += len(values)
        report_progress("score complete", unit="batch", completed=len(loader),
                        total=len(loader), device=self.device)
        self._scores = scores

    def anomaly_score(self) -> np.ndarray:
        if self._scores is None:
            raise RuntimeError("test_phase must be called before anomaly_score")
        return self._scores

    def param_statistic(self, save_file):
        if self.model is None:
            return
        with open(save_file, "w") as handle:
            handle.write(str(sum(p.numel() for p in self.model.parameters())))
