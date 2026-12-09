"""EasyTSAD adapter for the official NormFAAE implementation."""
import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.data_loader import SegDataLoader, get_statistics
from .upstream.filter import TransformerEncoder
from .upstream.utils_ import grad_clipping


class AdapStand(nn.Module):
    def __init__(self, n, mean, std, minimum, distance, continuous, device, eps):
        super().__init__()
        self.eps = eps
        for name, value in (("mean", mean), ("std", std), ("minimum", minimum),
                            ("distance", distance), ("continuous", continuous)):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32, device=device))
        self.L_mean = nn.Linear(n, n, bias=False)
        self.L_std = nn.Linear(n, n, bias=False)
        self.L_min = nn.Linear(n, n, bias=False)
        self.L_distance = nn.Linear(n, n, bias=False)
        self.L_continuous = nn.Linear(n, n, bias=False)
        with torch.no_grad():
            for layer in (self.L_mean, self.L_std, self.L_min, self.L_distance, self.L_continuous):
                layer.weight.add_(torch.eye(n))

    def forward(self, x):
        a = (x - self.L_mean(self.mean)) / (self.L_std(self.std).abs() + self.eps)
        b = (x - self.L_min(self.minimum)) / (self.L_distance(self.distance).abs() + self.eps)
        gate = torch.round(torch.sigmoid(self.L_continuous(self.continuous)))
        return a * gate + b * (1 - gate)


class Encoder(nn.Module):
    def __init__(self, n, hidden):
        super().__init__()
        self.rnn = nn.GRU(n, hidden, batch_first=True)

    def forward(self, x):
        return self.rnn(x)[1].squeeze(0)


class Decoder(nn.Module):
    def __init__(self, n, hidden):
        super().__init__()
        self.rnn = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n, bias=False)

    def forward(self, hidden, steps):
        output, _ = self.rnn(hidden.repeat(steps, 1, 1).permute(1, 0, 2), hidden.unsqueeze(0))
        return torch.flip(self.out(output), dims=[1])


class NormFAAE(BaseMethod):
    def __init__(self, params):
        self.p = dict(params)
        self.device = torch.device(self.p.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
        self.models = None
        self.score = None
        self.mask = None

    @staticmethod
    def _array(values, name):
        x = np.asarray(values)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[1] == 0:
            raise ValueError(f"{name} must have shape (time, features)")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} contains nonfinite values")
        return x

    def train_valid_phase(self, tsTrain):
        train = self._array(tsTrain.train, "train")
        test = self._array(tsTrain.test, "test")
        if len(train) == 0 or len(test) == 0:
            raise ValueError("NormFAAE requires nonempty training and test data for feature selection")
        if train.shape[1] != test.shape[1]:
            raise ValueError("train and test feature dimensions differ")
        self.mask = ~((np.ptp(train, axis=0) == 0) & (np.ptp(test, axis=0) == 0))
        if not self.mask.any():
            raise ValueError("NormFAAE removed every feature as constant")
        train = train[:, self.mask]
        distance, minimum, mean, std, continuous = get_statistics(train)
        seed = int(self.p.get("seed", 3407))
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.cuda.manual_seed_all(seed)
        window = int(self.p.get("win_size", 128))
        dataset = SegDataLoader(train, window, int(self.p.get("step", 8)))
        train_size = int(len(dataset) * float(self.p.get("train_fraction", 0.8)))
        valid_size = len(dataset) - train_size
        batch = int(self.p.get("batch_size", 128))
        if train_size < batch or valid_size == 0:
            raise ValueError("NormFAAE requires a full training batch and at least one validation window")
        training, validation = random_split(dataset, [train_size, valid_size])
        training = DataLoader(training, batch_size=batch, shuffle=True, drop_last=True)
        validation = DataLoader(validation, batch_size=batch, shuffle=False)
        n = train.shape[1]; hidden = int(self.p.get("num_hiddens", 128))
        stander = AdapStand(n, mean, std, minimum, distance, continuous, self.device, float(self.p.get("normalization_epsilon", 1e-8))).to(self.device)
        encoder = Encoder(n, hidden).to(self.device)
        decoder = Decoder(n, hidden).to(self.device)
        filt = TransformerEncoder(n, hidden, hidden, num_layers=int(self.p.get("num_layers", 4)), num_heads=int(self.p.get("num_heads", 4)), dropout=float(self.p.get("dropout", 0.5))).to(self.device)
        weight_decay = float(self.p.get("weight_decay", 1e-4)); lr1 = float(self.p.get("lr1", 1e-4))
        opt_ae = torch.optim.Adam([{'params': encoder.parameters()}, {'params': decoder.parameters()}], lr=lr1, weight_decay=weight_decay)
        opt_filter = torch.optim.Adam(filt.parameters(), lr=lr1, weight_decay=weight_decay)
        opt_stand = torch.optim.Adam(stander.parameters(), lr=float(self.p.get("lr2", 1e-4)), weight_decay=weight_decay)
        mse = nn.MSELoss(); epochs = int(self.p.get("num_epochs", 1000))
        alpha = float(self.p.get("alpha", 1.0)); clip = float(self.p.get("grad_clip", 1.0))
        patience = int(self.p.get("patience", 5)); best_loss = None; best_state = None; stale = 0
        report_progress("fit", unit="call", completed=0, total=1, device=self.device)
        for epoch in range(1, epochs + 1):
            for model in (stander, encoder, decoder, filt):
                model.train()
            for x in progress_iter(training, "fit", unit="batch", total=len(training), device=self.device, epoch=epoch, epochs=epochs):
                x = x.to(self.device); steps = x.shape[1]
                normalized = stander(x); first = decoder(encoder(normalized), steps); second = decoder(encoder(first), steps)
                residual = filt(normalized)
                loss = mse(first, normalized - residual * alpha) + mse(second, first)
                opt_ae.zero_grad(); opt_stand.zero_grad(); loss.backward()
                for model in (encoder, decoder, stander):
                    grad_clipping(model, clip)
                opt_ae.step(); opt_stand.step()
                normalized = stander(x); first = decoder(encoder(normalized), steps)
                residual = filt(normalized); residual2 = filt(first)
                loss = mse(residual, normalized - first) + torch.norm(residual, p=1) + torch.norm(residual2, p=1)
                opt_filter.zero_grad(); loss.backward(); grad_clipping(filt, clip); opt_filter.step()
            for model in (stander, encoder, decoder):
                model.eval()
            valid_loss = 0.0
            with torch.no_grad():
                for x in progress_iter(validation, "validate", unit="batch", total=len(validation), device=self.device, epoch=epoch, epochs=epochs):
                    x = x.to(self.device); normalized = stander(x)
                    reconstructed = decoder(encoder(normalized), x.shape[1])
                    valid_loss += float(mse(reconstructed, normalized) / mse(normalized, torch.zeros_like(normalized)))
            if not np.isfinite(valid_loss):
                raise FloatingPointError("NormFAAE validation loss is nonfinite")
            if best_loss is None or valid_loss <= best_loss:
                best_loss = valid_loss; stale = 0
                best_state = [copy.deepcopy(model.state_dict()) for model in (stander, encoder, decoder)]
            else:
                stale += 1
            report_progress("fit_epochs", unit="epoch", completed=epoch, total=epochs, device=self.device, epoch=epoch, epochs=epochs)
            if stale >= patience:
                break
        if best_state is None:
            raise ValueError("NormFAAE produced no validation checkpoint")
        for model, state in zip((stander, encoder, decoder), best_state):
            model.load_state_dict(state)
        self.models = (stander, encoder, decoder)
        report_progress("fit", unit="call", completed=1, total=1, device=self.device)

    def test_phase(self, tsData):
        if self.models is None:
            raise RuntimeError("NormFAAE must be fitted before scoring")
        x = self._array(tsData.test, "test")
        if x.shape[1] != len(self.mask):
            raise ValueError("test feature dimension differs from training")
        x = x[:, self.mask]
        w = int(self.p.get("win_size", 128))
        if int(self.p.get("test_step", 128)) != w:
            raise ValueError("NormFAAE test_step must equal win_size for timestamp alignment")
        if len(x) == 0:
            self.score = np.empty(0, dtype=np.float32)
            return
        tail = len(x) % w
        if tail:
            x = np.pad(x, ((0, w - tail), (0, 0)), mode="edge")
        loader = DataLoader(SegDataLoader(x, w, w), batch_size=int(self.p.get("batch_size", 128)), shuffle=False)
        stander, encoder, decoder = self.models
        for model in self.models:
            model.eval()
        scores = []
        report_progress("score", unit="call", completed=0, total=1, device=self.device)
        with torch.no_grad():
            for batch in progress_iter(loader, "score", unit="batch", total=len(loader), device=self.device):
                batch = batch.to(self.device); normalized = stander(batch)
                reconstructed = decoder(encoder(normalized), batch.shape[1])
                scores.append((reconstructed - normalized).pow(2).mean(dim=-1).cpu().numpy().reshape(-1))
        result = np.concatenate(scores)[:len(tsData.test)]
        if not np.isfinite(result).all():
            raise FloatingPointError("NormFAAE produced nonfinite scores")
        self.score = result
        report_progress("score", unit="call", completed=1, total=1, device=self.device)

    def anomaly_score(self):
        if self.score is None:
            raise RuntimeError("test_phase must be called before anomaly_score")
        return self.score
