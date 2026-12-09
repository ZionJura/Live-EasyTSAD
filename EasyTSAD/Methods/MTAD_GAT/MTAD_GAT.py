"""EasyTSAD adapter for the official MTAD-GAT implementation.

The first lookback scores are filled with the first available score. The
upstream SMAP/MSL concatenated-channel correction is omitted because EasyTSAD
series do not provide the upstream segment boundaries.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler

from .. import BaseMethod
from ...Runtime.Progress import progress_iter
from .upstream.mtad_gat import MTAD_GAT as Network


class _Windows(Dataset):
    def __init__(self, values, window):
        self.values = torch.from_numpy(values)
        self.window = window

    def __len__(self):
        return len(self.values) - self.window

    def __getitem__(self, index):
        return (self.values[index:index + self.window],
                self.values[index + self.window:index + self.window + 1])


class MTAD_GAT(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.window = int(self.params.get('lookback', 100))
        self.device = torch.device('cuda' if self.params.get('use_cuda', True) and torch.cuda.is_available() else 'cpu')
        self.score = None
        self.model = None
        self.scaler = None

    @staticmethod
    def _array(values):
        a = np.asarray(values, dtype=np.float32)
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim != 2 or not a.shape[1]:
            raise ValueError('MTAD_GAT expects a time-by-channel numeric array')
        # Upstream replaces NaNs when present; reject infinities explicitly.
        if np.isinf(a).any():
            raise ValueError('MTAD_GAT input contains infinite values')
        return np.ascontiguousarray(np.nan_to_num(a, nan=0.0))

    def _transform(self, values):
        a = self._array(values)
        if a.shape[1] != self.n_features:
            raise ValueError('MTAD_GAT input channel count differs from training')
        if self.scaler is not None:
            a = self.scaler.transform(a).astype(np.float32)
        if not np.isfinite(a).all():
            raise ValueError('MTAD_GAT normalized input is not finite')
        return np.ascontiguousarray(a)

    def _loss(self, x, y):
        predictions, reconstructions = self.model(x)
        if self.target_dims is not None:
            x = x[:, :, self.target_dims]
            y = y[:, :, self.target_dims]
        y = y.squeeze(1)
        return ((predictions - y).square().mean().sqrt()
                + (reconstructions - x).square().mean().sqrt())

    def _evaluate(self, loader, step, epoch=None):
        self.model.eval()
        with torch.no_grad():
            for x, y in progress_iter(loader, step, unit='batch', total=len(loader),
                                      device=self.device, epoch=epoch, epochs=self.epochs if epoch is not None else None):
                self._loss(x.to(self.device), y.to(self.device))

    def train_valid_phase(self, tsTrain):
        p = self.params
        train = self._array(tsTrain.train)
        self.n_features = train.shape[1]
        if self.window < 1 or len(train) <= self.window:
            raise ValueError('MTAD_GAT training length must exceed lookback')
        self.scaler = MinMaxScaler().fit(train) if p.get('normalize', True) else None
        train = self._transform(train)
        self.target_dims = p.get('target_dims')
        if isinstance(self.target_dims, int):
            self.target_dims = [self.target_dims]
        if self.target_dims is not None:
            self.target_dims = list(self.target_dims)
            if not self.target_dims or any(i < 0 or i >= self.n_features for i in self.target_dims):
                raise ValueError('MTAD_GAT target_dims must name existing channels')
        self.epochs = int(p.get('epochs', 30))
        batch_size = int(p.get('bs', 256))
        if self.epochs < 1 or batch_size < 1:
            raise ValueError('epochs and bs must be positive')
        dataset = _Windows(train, self.window)
        valid = getattr(tsTrain, 'valid', None)
        distinct = valid is not None and not np.array_equal(np.asarray(tsTrain.train), np.asarray(valid), equal_nan=True)
        if distinct and len(valid) > self.window:
            valid = self._transform(valid)
            train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=p.get('shuffle_dataset', True))
            val_loader = DataLoader(_Windows(valid, self.window), batch_size=batch_size)
        else:
            split_fraction = float(p.get('val_split', 0.1))
            if not 0 <= split_fraction < 1:
                raise ValueError('val_split must be in [0, 1)')
            if split_fraction == 0:
                train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=p.get('shuffle_dataset', True))
                val_loader = None
            else:
                indices = np.arange(len(dataset))
                if p.get('shuffle_dataset', True):
                    np.random.shuffle(indices)
                split = int(np.floor(split_fraction * len(indices)))
                train_loader = DataLoader(dataset, batch_size=batch_size, sampler=SubsetRandomSampler(indices[split:]))
                val_loader = (DataLoader(dataset, batch_size=batch_size, sampler=SubsetRandomSampler(indices[:split]))
                              if split else None)
        self.model = Network(
            self.n_features, self.window,
            self.n_features if self.target_dims is None else len(self.target_dims),
            kernel_size=p.get('kernel_size', 7), use_gatv2=p.get('use_gatv2', True),
            feat_gat_embed_dim=p.get('feat_gat_embed_dim'), time_gat_embed_dim=p.get('time_gat_embed_dim'),
            gru_n_layers=p.get('gru_n_layers', 1), gru_hid_dim=p.get('gru_hid_dim', 150),
            forecast_n_layers=p.get('fc_n_layers', 3), forecast_hid_dim=p.get('fc_hid_dim', 150),
            recon_n_layers=p.get('recon_n_layers', 1), recon_hid_dim=p.get('recon_hid_dim', 150),
            dropout=p.get('dropout', 0.3), alpha=p.get('alpha', 0.2)).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=p.get('init_lr', 0.001))
        self._evaluate(train_loader, 'initial training evaluation')
        if val_loader is not None:
            self._evaluate(val_loader, 'initial validation evaluation')
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for x, y in progress_iter(train_loader, 'training', unit='batch', total=len(train_loader),
                                      device=self.device, epoch=epoch, epochs=self.epochs):
                optimizer.zero_grad()
                loss = self._loss(x.to(self.device), y.to(self.device))
                loss.backward()
                optimizer.step()
            if val_loader is not None:
                self._evaluate(val_loader, 'validation', epoch)
        # Upstream's validation checkpoint comparison saves the last epoch.

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('MTAD_GAT must be trained before scoring')
        values = self._transform(tsData.test)
        if len(values) <= self.window:
            raise ValueError('MTAD_GAT test length must exceed lookback')
        loader = DataLoader(_Windows(values, self.window), batch_size=256, shuffle=False)
        forecasts, reconstructions = [], []
        self.model.eval()
        with torch.no_grad():
            for x, y in progress_iter(loader, 'scoring', unit='batch', total=len(loader), device=self.device):
                x, y = x.to(self.device), y.to(self.device)
                forecast, _ = self.model(x)
                _, recon = self.model(torch.cat((x[:, 1:, :], y), dim=1))
                forecasts.append(forecast.cpu().numpy())
                reconstructions.append(recon[:, -1, :].cpu().numpy())
        actual = values[self.window:]
        if self.target_dims is not None:
            actual = actual[:, self.target_dims]
        scores = np.abs(np.concatenate(forecasts) - actual) + self.params.get('gamma', 1.0) * np.abs(np.concatenate(reconstructions) - actual)
        if self.params.get('scale_scores', False):
            q75, q25 = np.percentile(scores, [75, 25], axis=0)
            scores = (scores - np.median(scores, axis=0)) / (1 + q75 - q25)
        scores = scores.mean(axis=1)
        if self.params.get('use_mov_av', False):
            scores = pd.Series(scores).ewm(span=max(1, int(256 * self.window * 0.05))).mean().to_numpy()
        if not np.isfinite(scores).all():
            raise ValueError('MTAD_GAT produced nonfinite anomaly scores')
        self.score = np.concatenate((np.full(self.window, scores[0]), scores))

    def anomaly_score(self):
        return self.score
