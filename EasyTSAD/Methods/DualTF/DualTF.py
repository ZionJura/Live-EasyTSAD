"""EasyTSAD interface for the released DualTF time and frequency models."""
import copy
import math

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import report_progress
from .upstream.model import TimeTransformer, FrequencyTransformer as frequency_module


def _device_attention_init(self, win_size, mask_flag=True, scale=None, attention_dropout=0.0, output_attention=False):
    torch.nn.Module.__init__(self)
    self.scale = scale
    self.mask_flag = mask_flag
    self.output_attention = output_attention
    self.dropout = torch.nn.Dropout(attention_dropout)
    positions = torch.arange(win_size, dtype=torch.float32)
    self.register_buffer('distances', (positions[:, None] - positions[None, :]).abs(), persistent=False)


def _device_attention_forward(self, queries, keys, values, sigma, attn_mask):
    batch, length, heads, width = queries.shape
    scale = self.scale or 1. / math.sqrt(width)
    scores = torch.einsum('blhe,bshe->bhls', queries, keys)
    if self.mask_flag:
        if attn_mask is None:
            mask = torch.triu(torch.ones((batch, 1, length, length), dtype=torch.bool, device=queries.device), diagonal=1)
        else:
            mask = attn_mask.mask
        scores.masked_fill_(mask, -np.inf)
    attn = scale * scores
    sigma = sigma.transpose(1, 2)
    window_size = attn.shape[-1]
    sigma = torch.sigmoid(sigma * 5) + 1e-5
    sigma = torch.pow(3, sigma) - 1
    sigma = sigma.unsqueeze(-1).repeat(1, 1, 1, window_size)
    prior = self.distances.unsqueeze(0).unsqueeze(0).repeat(sigma.shape[0], sigma.shape[1], 1, 1)
    prior = 1.0 / (math.sqrt(2 * math.pi) * sigma) * torch.exp(-prior ** 2 / 2 / (sigma ** 2))
    series = self.dropout(torch.softmax(attn, dim=-1))
    result = torch.einsum('bhls,bshd->blhd', series, values)
    if self.output_attention:
        return result.contiguous(), series, prior, sigma
    return result.contiguous(), None


# The released attention layers force CUDA. Keep their calculations unchanged,
# but register distances as a buffer so model.to(device) moves them correctly.
for _attention in (TimeTransformer.AnomalyAttention, frequency_module.FrequencyAttention):
    _attention.__init__ = _device_attention_init
    _attention.forward = _device_attention_forward

AnomalyTransformer = TimeTransformer.AnomalyTransformer
FrequencyTransformer = frequency_module.FrequencyTransformer


def _kl(p, q):
    return (p * (torch.log(p + 0.0001) - torch.log(q + 0.0001))).sum(dim=-1).mean(dim=1)


class _Windows(Dataset):
    def __init__(self, values, length, nest, frequency):
        self.values, self.length, self.nest, self.frequency = values, length, nest, frequency

    def __len__(self):
        return len(self.values) - self.length + 1

    def __getitem__(self, index):
        window = torch.as_tensor(self.values[index:index + self.length], dtype=torch.float32)
        if self.frequency:
            # unfold yields [inner windows, channels, inner length].
            inner = window.unfold(0, self.nest, 1).permute(0, 2, 1)
            spectrum = torch.fft.fft(inner, dim=1).abs() / self.nest
            window = spectrum[:, :self.nest // 2, :].reshape(-1, window.shape[1])
        return window


class DualTF(BaseMethod):
    def __init__(self, params):
        self.params = params
        self.length = int(params.get('seq_length', 100))
        self.nest = int(params.get('nest_length', 25))
        self.batch_size = int(params.get('batch_size', 64))
        self.lr = float(params.get('lr', 0.0001))
        self.epochs = int(params.get('num_epochs', 10))
        self.k = float(params.get('k', 5))
        self.patience = int(params.get('early_stopping_patience', 3))
        self.temperature = float(params.get('temperature', 50))
        if int(params.get('step', 1)) != 1:
            raise ValueError('DualTF requires step=1 for frequency alignment')
        if self.nest < 2 or self.nest > self.length:
            raise ValueError('DualTF requires 2 <= nest_length <= seq_length')
        if self.batch_size < 1 or self.epochs < 1 or self.patience < 1:
            raise ValueError('batch_size, num_epochs, and early_stopping_patience must be positive')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.score = None

    def _array(self, values, split):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or len(values) < self.length or values.shape[1] == 0:
            raise ValueError(f'DualTF {split} must be [time, channels] with at least {self.length} points')
        if not np.isfinite(values).all():
            raise ValueError(f'DualTF {split} contains non-finite values')
        return values

    def _loader(self, values, frequency, shuffle=False):
        return DataLoader(_Windows(values, self.length, self.nest, frequency), batch_size=self.batch_size, shuffle=shuffle)

    def _model(self, channels, frequency):
        length = (self.length - self.nest + 1) * (self.nest // 2) if frequency else self.length
        if length > 5000:
            raise ValueError('DualTF transformer positional embedding supports at most 5000 tokens')
        cls = FrequencyTransformer if frequency else AnomalyTransformer
        p = self.params
        return cls(win_size=length, enc_in=channels, c_out=channels,
                   d_model=int(p.get('d_model', 512)), n_heads=int(p.get('n_heads', 8)),
                   e_layers=int(p.get('e_layers', 3)), d_ff=int(p.get('d_ff', 512)),
                   dropout=float(p.get('dropout', 0.0)), activation=p.get('activation', 'gelu')).to(self.device)

    def _losses(self, model, x):
        output, series, priors, _ = model(x)
        series_loss = 0
        prior_loss = 0
        for s, p in zip(series, priors):
            p = p / p.sum(dim=-1, keepdim=True)
            series_loss = series_loss + (_kl(s, p.detach()).mean() + _kl(p.detach(), s).mean())
            prior_loss = prior_loss + (_kl(p, s.detach()).mean() + _kl(s.detach(), p).mean())
        reconstruction = torch.nn.functional.mse_loss(output, x)
        return reconstruction - self.k * series_loss / len(priors), reconstruction + self.k * prior_loss / len(priors)

    def _fit(self, train, valid, frequency):
        model = self._model(train.shape[1], frequency)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        train_loader = self._loader(train, frequency, True)
        valid_loader = self._loader(valid, frequency)
        best = None
        best_losses = None
        stale = 0
        branch = "frequency" if frequency else "time"
        for epoch in range(self.epochs):
            report_progress(branch + "_fit", unit="batch", completed=0, total=len(train_loader),
                            epoch=epoch + 1, epochs=self.epochs)
            model.train()
            for batch_index, x in enumerate(train_loader, 1):
                x = x.to(self.device)
                optimizer.zero_grad()
                loss1, loss2 = self._losses(model, x)
                loss1.backward(retain_graph=True)
                loss2.backward()
                optimizer.step()
                report_progress(branch + "_fit", unit="batch", completed=batch_index, total=len(train_loader),
                                epoch=epoch + 1, epochs=self.epochs)
            model.eval()
            losses = []
            report_progress(branch + "_validate", unit="batch", completed=0, total=len(valid_loader),
                            epoch=epoch + 1, epochs=self.epochs)
            with torch.no_grad():
                for batch_index, x in enumerate(valid_loader, 1):
                    losses.append([v.item() for v in self._losses(model, x.to(self.device))])
                    report_progress(branch + "_validate", unit="batch", completed=batch_index,
                                    total=len(valid_loader), epoch=epoch + 1, epochs=self.epochs)
            current = np.mean(losses, axis=0)
            if not np.isfinite(current).all():
                raise ValueError('DualTF validation loss is non-finite')
            if best_losses is None or (current <= best_losses).all():
                best_losses = current
                best = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    report_progress(branch + "_early_stop", epoch=epoch + 1, epochs=self.epochs)
                    break
            for group in optimizer.param_groups:
                group['lr'] = self.lr * (0.5 ** epoch)
        model.load_state_dict(best)
        model.eval()
        return model

    def train_valid_phase(self, tsTrain):
        train = self._array(tsTrain.train, 'train')
        valid = self._array(tsTrain.valid, 'validation')
        if train.shape[1] != valid.shape[1]:
            raise ValueError('DualTF train and validation channel counts differ')
        self.scaler = MinMaxScaler().fit(train)
        train = self.scaler.transform(train).astype(np.float32)
        valid = self.scaler.transform(valid).astype(np.float32)
        self.time_model = self._fit(train, valid, False)
        self.freq_model = self._fit(train, valid, True)

    def _energies(self, model, values, frequency):
        results = []
        loader = self._loader(values, frequency)
        step = "frequency_score" if frequency else "time_score"
        report_progress(step, unit="batch", completed=0, total=len(loader))
        with torch.no_grad():
            for batch_index, x in enumerate(loader, 1):
                x = x.to(self.device)
                output, series, priors, _ = model(x)
                discrepancy = 0
                for s, p in zip(series, priors):
                    p = p / p.sum(dim=-1, keepdim=True)
                    discrepancy = discrepancy + self.temperature * (_kl(s, p) + _kl(p, s))
                energy = torch.softmax(-discrepancy, dim=-1) * ((x - output) ** 2).mean(dim=-1)
                results.append(energy.cpu().numpy())
                report_progress(step, unit="batch", completed=batch_index, total=len(loader))
        return np.concatenate(results)

    @staticmethod
    def _overlap(windows, length):
        total = np.zeros(length, dtype=np.float64)
        counts = np.zeros(length, dtype=np.float64)
        width = windows.shape[1]
        for start, window in enumerate(windows):
            total[start:start + width] += window
            counts[start:start + width] += 1
        return total / counts

    @staticmethod
    def _normalize(values):
        span = values.max() - values.min()
        return (values - values.min()) / span if span > 0 else np.zeros_like(values)

    def test_phase(self, tsData):
        values = self._array(tsData.test, 'test')
        if values.shape[1] != self.scaler.n_features_in_:
            raise ValueError('DualTF train and test channel counts differ')
        values = self.scaler.transform(values).astype(np.float32)
        time_energy = self._energies(self.time_model, values, False)
        frequency_energy = self._energies(self.freq_model, values, True)
        inner_count = self.length - self.nest + 1
        nested = frequency_energy.reshape(-1, inner_count, self.nest // 2)
        inner_scores = np.exp(2 * np.linalg.norm(nested.astype(np.float64), axis=2))
        inner_coverage = np.convolve(np.ones(inner_count), np.ones(self.nest))
        aligned = np.stack([np.convolve(row, np.ones(self.nest)) / inner_coverage for row in inner_scores])
        time_score = self._overlap(time_energy, len(values))
        frequency_score = self._overlap(aligned, len(values))
        self.score = self._normalize(time_score) + self._normalize(frequency_score)

    def anomaly_score(self):
        return self.score
