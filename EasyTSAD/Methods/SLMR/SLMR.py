"""EasyTSAD interface for the upstream masked forecasting/reconstruction model."""

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.se_in_gru_zhiqian import Res2NetBottleneck


class _Windows(Dataset):
    def __init__(self, values, window, ratio, mean_length):
        self.values = torch.from_numpy(values)
        self.window = window
        self.ratio = ratio
        self.mean_length = mean_length

    def __len__(self):
        return len(self.values) - self.window

    def __getitem__(self, index):
        x = self.values[index:index + self.window]
        mask = np.ones(x.shape, dtype=bool)
        p_mask = 1 / self.mean_length
        probabilities = (p_mask, p_mask * self.ratio / (1 - self.ratio))
        for feature in range(x.shape[1]):
            state = int(np.random.rand() > self.ratio)
            for t in range(self.window):
                mask[t, feature] = state
                if np.random.rand() < probabilities[state]:
                    state = 1 - state
        return x, x * torch.from_numpy(mask), self.values[index + self.window:index + self.window + 1]


class SLMR(BaseMethod):
    def __init__(self, params):
        self.p = params
        self.window = int(params.get('lookback', 10))
        self.epochs = int(params.get('epochs', 1))
        self.batch_size = int(params.get('bs', 256))
        self.ratio = float(params.get('mask_ratio', 0.03))
        self.mean_length = float(params.get('mask_mean_length', 3))
        self.target_dims = params.get('target_dims')
        if self.target_dims is not None:
            self.target_dims = list(self.target_dims)
        if self.window < 2 or self.window % 2:
            raise ValueError('SLMR requires an even lookback of at least 2')
        if self.epochs < 1 or self.batch_size < 1 or not 0 <= self.ratio < 1 or self.mean_length < 1:
            raise ValueError('Invalid SLMR training or masking parameters')
        self.model = None
        self.scores = None
        self.scaler = None

    @staticmethod
    def _array(values, name):
        a = np.asarray(values, dtype=np.float32)
        if a.ndim != 2 or not len(a):
            raise ValueError(f'SLMR requires a nonempty time-by-channel {name} array')
        if np.isnan(a).any():
            a = np.nan_to_num(a)
        if not np.isfinite(a).all():
            raise ValueError(f'SLMR {name} contains nonfinite values')
        return a

    def _windows(self, values):
        return _Windows(values, self.window, self.ratio, self.mean_length)

    def _losses(self, x, mask, y):
        x, mask, y = x.to(self.device), mask.to(self.device), y.to(self.device)
        predictions, reconstructions = self.model(mask)
        if self.target_dims is not None:
            x = x[:, :, self.target_dims]
            y = y[:, :, self.target_dims]
        if predictions.ndim == 3:
            predictions = predictions.squeeze(1)
        if y.ndim == 3:
            y = y.squeeze(1)
        return (torch.sqrt(torch.nn.functional.mse_loss(predictions, y)),
                torch.sqrt(torch.nn.functional.mse_loss(reconstructions, x)))

    def _evaluate(self, loader, stage, epoch=None):
        self.model.eval()
        with torch.no_grad():
            for x, mask, y in progress_iter(loader, stage, unit='batch', total=len(loader),
                                             device=self.device, epoch=epoch, epochs=self.epochs if epoch else None):
                self._losses(x, mask, y)

    def train_valid_phase(self, tsTrain):
        train = self._array(tsTrain.train, 'training')
        self.channels = train.shape[1]
        if self.channels < 16:
            raise ValueError('SLMR requires at least 16 input channels for its SE layer')
        if len(train) <= self.window:
            raise ValueError('SLMR training length must exceed the lookback')
        if self.target_dims is not None and (not self.target_dims or min(self.target_dims) < 0 or max(self.target_dims) >= self.channels):
            raise ValueError('SLMR target_dims must identify existing channels')
        if not self.p.get('use_cuda', True) or not torch.cuda.is_available():
            raise RuntimeError('The upstream SLMR model requires CUDA')
        self.device = torch.device('cuda')
        if self.p.get('normalize', True):
            report_progress('fit training normalization', device=self.device)
            self.scaler = MinMaxScaler().fit(train)
            train = self.scaler.transform(train).astype(np.float32)
        else:
            self.scaler = None
        dataset = self._windows(train)
        split_fraction = float(self.p.get('val_split', 0.1))
        if not 0 <= split_fraction < 1:
            raise ValueError('SLMR val_split must be in [0, 1)')
        split = int(np.floor(split_fraction * len(dataset)))
        indices = np.arange(len(dataset))
        if self.p.get('shuffle_dataset', True):
            np.random.shuffle(indices)
        if split_fraction:
            train_loader = DataLoader(dataset, batch_size=self.batch_size, sampler=SubsetRandomSampler(indices[split:]))
            val_loader = (DataLoader(dataset, batch_size=self.batch_size, sampler=SubsetRandomSampler(indices[:split]))
                          if split else None)
        else:
            train_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=self.p.get('shuffle_dataset', True))
            val_loader = None
        out_dim = self.channels if self.target_dims is None else len(self.target_dims)
        self.model = Res2NetBottleneck(
            inplanes=self.channels, planes=int(self.p.get('planes', 150)), out_dim=out_dim,
            window=self.window, gru_hid_dim=int(self.p.get('gru_hid_dim', 150)),
            gru_n_layers=int(self.p.get('gru_n_layers', 1)), fc_hid_dim=int(self.p.get('fc_hid_dim', 150)),
            fc_n_layers=int(self.p.get('fc_n_layers', 1)), recon_hid_dim=int(self.p.get('recon_hid_dim', 150)),
            recon_n_layers=int(self.p.get('recon_n_layers', 1)), downsample=True,
            dropout=float(self.p.get('dropout', 0.3)), stride=int(self.p.get('conv_stride', 1)),
            scales=int(self.p.get('scales', 5)), groups=int(self.p.get('groups', 6)),
            se=bool(self.p.get('se', True)), norm_layer=None).to(self.device)
        # The upstream SE layer writes score.npy on every forward; its value is not used.
        if self.model.se is not None:
            se = self.model.se
            se.forward = lambda x: x * se.sigmoid(se.fc2(se.relu(se.fc1(se.avg_pool(x)))))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.p.get('init_lr', 0.001)))
        self._evaluate(train_loader, 'initial training evaluation')
        if val_loader is not None:
            self._evaluate(val_loader, 'initial validation evaluation')
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for x, mask, y in progress_iter(train_loader, 'training', unit='batch', total=len(train_loader),
                                             device=self.device, epoch=epoch, epochs=self.epochs):
                optimizer.zero_grad()
                forecast, reconstruction = self._losses(x, mask, y)
                (forecast + reconstruction).backward()
                optimizer.step()
            if val_loader is not None:
                self._evaluate(val_loader, 'validation', epoch)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('SLMR must be trained before scoring')
        values = self._array(tsData.test, 'test')
        if values.shape[1] != self.channels:
            raise ValueError('SLMR test channels must match training channels')
        if len(values) <= self.window:
            raise ValueError('SLMR test length must exceed the lookback')
        if self.scaler is not None:
            values = self.scaler.transform(values).astype(np.float32)
        loader = DataLoader(self._windows(values), batch_size=256, shuffle=False)
        predictions, reconstructions = [], []
        self.model.eval()
        with torch.no_grad():
            for x, _, y in progress_iter(loader, 'scoring', unit='batch', total=len(loader), device=self.device):
                x, y = x.to(self.device), y.to(self.device)
                pred, _ = self.model(x)
                _, recon = self.model(torch.cat((x[:, 1:, :], y), dim=1))
                predictions.append(pred.cpu().numpy())
                reconstructions.append(recon[:, -1, :].cpu().numpy())
        actual = values[self.window:]
        if self.target_dims is not None:
            actual = actual[:, self.target_dims]
        errors = np.abs(np.concatenate(predictions) - actual) + float(self.p.get('gamma', 0.8)) * np.abs(np.concatenate(reconstructions) - actual)
        if self.p.get('scale_scores', False):
            q75, q25 = np.percentile(errors, [75, 25], axis=0)
            errors = (errors - np.median(errors, axis=0)) / (0.1 + q75 - q25)
        scores = errors.mean(axis=1)
        if self.p.get('use_mov_av', False):
            scores = pd.Series(scores).ewm(span=int(256 * self.window * 0.05)).mean().to_numpy()
        if not np.isfinite(scores).all():
            raise ValueError('SLMR produced nonfinite anomaly scores')
        self.scores = np.concatenate((np.full(self.window, scores[0]), scores))

    def anomaly_score(self):
        return self.scores
