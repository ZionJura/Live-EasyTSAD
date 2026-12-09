"""EasyTSAD adapter for the official MAN-QSM model and objective."""
import copy

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.model.AnomalyTransformer import AnomalyTransformer


def _matrix(values, name):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.shape[1]:
        raise ValueError(f"{name} must have shape [time] or [time, channels]")
    return values


class _Windows(Dataset):
    def __init__(self, values, window, starts):
        self.values = np.asarray(values, dtype=np.float32)
        self.window = window
        self.starts = starts

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        return torch.from_numpy(self.values[start:start + self.window])


def _kl(p, q):
    return torch.mean(torch.sum(p * (torch.log(p + 0.0001) - torch.log(q + 0.0001)), dim=-1), dim=1)


def _objectives(output, inputs, series, prior, k):
    series_loss = 0.0
    prior_loss = 0.0
    for s, p in zip(series, prior):
        p = p / p.sum(dim=-1, keepdim=True)
        series_loss = series_loss + _kl(s, p.detach()).mean() + _kl(p.detach(), s).mean()
        prior_loss = prior_loss + _kl(p, s.detach()).mean() + _kl(s.detach(), p).mean()
    rec = torch.mean((output - inputs) ** 2)
    return rec - k * series_loss / len(prior), rec + k * prior_loss / len(prior)


def _energy(output, inputs, series, prior, sparsity):
    discrepancy = 0.0
    sparse = 0.0
    for s, p, m in zip(series, prior, sparsity):
        p = p / p.sum(dim=-1, keepdim=True)
        discrepancy = discrepancy + 50 * (_kl(s, p.detach()) + _kl(p, s.detach()))
        sparse = sparse + m.mean(dim=-2)
    return torch.softmax(-discrepancy + sparse, dim=-1) * ((inputs - output) ** 2).mean(dim=-1)


class MAN_QSM(BaseMethod):
    def __init__(self, params):
        self.params = params
        self.window = int(params.get("win_size", 100))
        if self.window != 100:
            raise ValueError("The upstream MAN-QSM attention requires win_size=100")
        self.batch_size = int(params.get("batch_size", 32))
        self.epochs = int(params.get("num_epochs", 10))
        self.step = int(params.get("step", 1))
        if self.batch_size < 1 or self.epochs < 1 or self.step < 1:
            raise ValueError("batch_size, num_epochs and step must be positive")
        self.device = torch.device("cuda:0")
        self.scaler = StandardScaler()
        self.model = None
        self.__anomaly_score = None

    def _prepare(self, values, name):
        values = _matrix(values, name)
        if len(values) < self.window:
            raise ValueError(f"{name} requires at least {self.window} observations")
        if self.params.get("nan_to_num", False):
            values = np.nan_to_num(values)
        return values

    def _loader(self, values, starts, shuffle=False):
        return DataLoader(_Windows(values, self.window, starts), batch_size=self.batch_size,
                          shuffle=shuffle, num_workers=0, drop_last=False)

    def train_valid_phase(self, tsTrain):
        self.model = None
        self.__anomaly_score = None
        train = self._prepare(tsTrain.train, "train")
        valid = self._prepare(tsTrain.valid, "valid")
        if train.shape[1] != valid.shape[1]:
            raise ValueError("train and valid channel counts differ")
        if not torch.cuda.is_available():
            raise RuntimeError("Official MAN-QSM attention requires CUDA")
        report_progress("fit training scaler", unit="call", completed=0, total=1)
        self.scaler.fit(train)
        report_progress("fit training scaler", unit="call", completed=1, total=1)
        train = self.scaler.transform(train)
        valid = self.scaler.transform(valid)
        train_loader = self._loader(train, range(0, len(train) - self.window + 1, self.step), True)
        valid_loader = self._loader(valid, range(0, len(valid) - self.window + 1, self.step))
        p = self.params
        channels = train.shape[1]
        self.model = AnomalyTransformer(
            win_size=self.window, enc_in=channels, c_out=channels,
            mask_dot=int(p.get("mask_dot", 6)), series_mask=int(p.get("series_mask", 2)),
            beta=int(p.get("beta", 2)), d_model=int(p.get("d_model", 512)),
            n_heads=int(p.get("n_heads", 8)), e_layers=int(p.get("e_layers", 3)),
            d_ff=int(p.get("d_ff", 512)), dropout=float(p.get("dropout", 0.0)),
            activation=p.get("activation", "gelu")).to(self.device)
        lr = float(p.get("lr", 0.01))
        k = float(p.get("k", 3))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        best = None
        checkpoint = None
        bad_epochs = 0
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch in progress_iter(train_loader, "train", unit="batch", device=self.device,
                                       epoch=epoch, epochs=self.epochs):
                batch = batch.to(self.device)
                optimizer.zero_grad()
                output, series, prior, _, _ = self.model(batch)
                loss1, loss2 = _objectives(output, batch, series, prior, k)
                loss1.backward(retain_graph=True)
                loss2.backward()
                optimizer.step()
            self.model.eval()
            losses = []
            with torch.no_grad():
                for batch in progress_iter(valid_loader, "validate", unit="batch", device=self.device,
                                           epoch=epoch, epochs=self.epochs):
                    batch = batch.to(self.device)
                    output, series, prior, _, _ = self.model(batch)
                    loss1, loss2 = _objectives(output, batch, series, prior, k)
                    losses.append((loss1.item(), loss2.item()))
            current = np.mean(losses, axis=0)
            if best is None or (current[0] <= best[0] and current[1] <= best[1]):
                best = current
                checkpoint = copy.deepcopy(self.model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= 3:
                    break
            for group in optimizer.param_groups:
                group["lr"] = lr * (0.5 ** (epoch - 1))
        self.model.load_state_dict(checkpoint)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("train_valid_phase must complete before test_phase")
        self.__anomaly_score = None
        test = self._prepare(tsData.test, "test")
        if test.shape[1] != self.scaler.n_features_in_:
            raise ValueError("test and train channel counts differ")
        test = self.scaler.transform(test)
        full = len(test) // self.window
        tail = len(test) % self.window
        starts = [i * self.window for i in range(full)]
        if tail:
            starts.append(len(test) - self.window)
        loader = self._loader(test, starts)
        self.model.eval()
        scores = []
        with torch.no_grad():
            for batch in progress_iter(loader, "score", unit="batch", device=self.device):
                batch = batch.to(self.device)
                output, series, prior, _, sparsity = self.model(batch)
                scores.append(_energy(output, batch, series, prior, sparsity).cpu().numpy())
        scores = np.concatenate(scores, axis=0)
        blocks = scores[:full].reshape(-1)
        self.__anomaly_score = np.concatenate((blocks, scores[-1, -tail:])) if tail else blocks

    def anomaly_score(self):
        return self.__anomaly_score
