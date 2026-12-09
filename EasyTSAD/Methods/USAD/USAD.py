"""EasyTSAD integration of the official USAD implementation."""
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _load_upstream():
    # The repository uses a script-local absolute import. Resolve it in this
    # package so other methods' modules named "utils" cannot be picked up.
    path = Path(__file__).parent / "upstream" / "usad.py"
    source = path.read_text(encoding="utf-8").replace(
        "from utils import *", "from .utils import *", 1)
    module = ModuleType(__package__ + ".upstream.usad")
    module.__package__ = __package__ + ".upstream"
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def _matrix(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError(f"USAD {name} must have shape [time] or [time, channels]")
    if not np.isfinite(values).all():
        raise ValueError(f"USAD {name} must contain only finite values")
    return values


class _Windows(Dataset):
    def __init__(self, values, window):
        self.values = torch.as_tensor(np.asarray(values, dtype=np.float32))
        self.window = window

    def __len__(self):
        return max(0, len(self.values) - self.window + 1)

    def __getitem__(self, index):
        return (self.values[index:index + self.window].reshape(-1),)


class _ProgressLoader:
    def __init__(self, loader, step, device, epochs=None):
        self.loader, self.step, self.device = loader, step, device
        self.epochs, self.epoch = epochs, 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        if self.epochs is not None:
            self.epoch += 1
        return iter(progress_iter(self.loader, self.step, unit="batch",
                                  total=len(self.loader), device=self.device,
                                  epoch=self.epoch if self.epochs is not None else None,
                                  epochs=self.epochs))


class USAD(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.window = int(params.get("window_size", 12))
        self.hidden = int(params.get("hidden_size", 100))
        self.batch_size = int(params.get("batch_size", 7919))
        self.epochs = int(params.get("epochs", 100))
        self.fraction = float(params.get("train_fraction", 0.8))
        self.alpha = float(params.get("alpha", 0.5))
        self.beta = float(params.get("beta", 0.5))
        self.lr = float(params.get("learning_rate", 0.001))
        if min(self.window, self.hidden, self.batch_size, self.epochs) < 1:
            raise ValueError("USAD window_size, hidden_size, batch_size and epochs must be positive")
        if not 0 < self.fraction < 1 or not np.isfinite([self.alpha, self.beta, self.lr]).all() or self.lr <= 0:
            raise ValueError("USAD requires 0 < train_fraction < 1, finite score weights and positive learning rate")
        if int(params.get("stride", 1)) != 1:
            raise ValueError("USAD endpoint alignment requires stride=1")
        if params.get("optimizer", "Adam") != "Adam":
            raise ValueError("USAD supports the upstream Adam optimizer")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.scores = None

    def _loader(self, values, step, epochs=None):
        data = _Windows(values, self.window)
        loader = DataLoader(data, batch_size=self.batch_size,
                            shuffle=bool(self.params.get("shuffle", False)) if step == "train" else False,
                            num_workers=int(self.params.get("num_workers", 0)))
        return _ProgressLoader(loader, step, self.device, epochs)

    def train_valid_phase(self, tsTrain):
        self.model, self.scores = None, None
        raw_train = np.asarray(tsTrain.train)
        raw_valid = getattr(tsTrain, "valid", None)
        train = _matrix(raw_train, "training data")
        if raw_valid is None or np.shares_memory(raw_train, np.asarray(raw_valid)) or np.array_equal(raw_train, np.asarray(raw_valid)):
            split = int(len(train) * self.fraction)
            train, valid = train[:split], train[split:]
        else:
            valid = _matrix(raw_valid, "validation data")
        if train.shape[1] != valid.shape[1]:
            raise ValueError("USAD training and validation channel counts must match")
        if min(len(train), len(valid)) < self.window:
            raise ValueError("USAD needs at least window_size observations in each training and validation split")
        if train.shape[1] * self.window < 4:
            raise ValueError("USAD window_size times channel count must be at least 4")
        self.channels = train.shape[1]
        self.scaler = MinMaxScaler()
        report_progress("fit_scaler_start", device=self.device)
        self.scaler.fit(train)
        report_progress("fit_scaler_complete", device=self.device)
        train_loader = self._loader(self.scaler.transform(train), "train", self.epochs)
        valid_loader = self._loader(self.scaler.transform(valid), "validation", self.epochs)
        upstream = _load_upstream()
        model = upstream.UsadModel(self.window * self.channels, self.window * self.hidden).to(self.device)
        def optimizer(parameters):
            return torch.optim.Adam(parameters, lr=self.lr)
        report_progress("training_start", device=self.device)
        self.history = upstream.training(self.epochs, model, train_loader, valid_loader, opt_func=optimizer)
        report_progress("training_complete", device=self.device)
        self.upstream, self.model = upstream, model

    def test_phase(self, tsData):
        self.scores = None
        if self.model is None:
            raise RuntimeError("USAD must be trained before scoring")
        test = _matrix(tsData.test, "test data")
        if test.shape[1] != self.channels:
            raise ValueError("USAD test channel count must match training")
        length = len(test)
        if length == 0:
            self.scores = np.empty(0, dtype=np.float64)
            return
        test = self.scaler.transform(test)
        if length < self.window:
            test = np.pad(test, ((self.window - length, 0), (0, 0)), mode="edge")
        loader = self._loader(test, "score")
        self.model.eval()
        report_progress("scoring_start", device=self.device)
        parts = self.upstream.testing(self.model, loader, alpha=self.alpha, beta=self.beta)
        report_progress("scoring_complete", device=self.device)
        values = torch.cat(parts).detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("USAD produced nonfinite anomaly scores")
        self.scores = (np.full(length, values[0]) if length < self.window else
                       np.concatenate((np.full(self.window - 1, values[0]), values)))

    def anomaly_score(self):
        return self.scores
