"""EasyTSAD adapter for the official STGAT-MAD reconstruction model."""
import random

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset, Subset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.stgat import STGAT


class _Windows(Dataset):
    def __init__(self, values, window, stride):
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.window = window
        self.targets = range(window, len(values), stride)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        t = self.targets[index]
        return self.values[t - self.window:t], self.values[t]


def _array(values, features=None):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError('STGAT_MAD requires a time-by-feature numeric array')
    if features is not None and values.shape[1] != features:
        raise ValueError('Training and test feature counts must match')
    if not np.isfinite(values).all():
        raise ValueError('STGAT_MAD requires finite input values')
    return values


def _edges(size, temporal=False):
    pairs = [(source, target) for target in range(size) for source in range(size)
             if source < target if temporal] if temporal else [
                 (source, target) for target in range(size) for source in range(size)
                 if source != target]
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous().unsqueeze(0)


class STGAT_MAD(BaseMethod):
    def __init__(self, params):
        defaults = dict(batch=32, epoch=1, lr=0.001, slide_win=30, slide_stride=1,
                        normalize=True, val_ratio=0.1, random_seed=12, device='auto',
                        scale_scores=True, kernel_size=7, layer_numb=2,
                        lstm_n_layers=2, lstm_hid_dim=64, recon_n_layers=2,
                        recon_hid_dim=150, alpha=0.2, dropout=0.3)
        defaults.update(params)
        self.params = defaults
        requested = defaults['device']
        self.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                                   if requested == 'auto' else requested)
        self.model = None
        self.score = None

    def train_valid_phase(self, tsTrain):
        p = self.params
        train = _array(tsTrain.train)
        self.features = train.shape[1]
        self.scaler = None
        if p['normalize']:
            report_progress('fit training scaler', device=self.device)
            self.scaler = MinMaxScaler().fit(train)
            report_progress('training scaler fitted', device=self.device)
            train = self.scaler.transform(train)
        dataset = _Windows(train, int(p['slide_win']), int(p['slide_stride']))
        n = len(dataset)
        n_valid = int(n * p['val_ratio'])
        n_train_use = int(n * (1 - p['val_ratio']))
        if n_valid < 1 or n_train_use < 1 or n - n_valid < 1:
            raise ValueError('STGAT_MAD needs enough training windows for training and validation')
        seed = int(p['random_seed'])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        start = random.randrange(n_train_use)
        train_indices = list(range(start)) + list(range(start + n_valid, n))
        valid_indices = list(range(start, start + n_valid))
        train_loader = DataLoader(Subset(dataset, train_indices), batch_size=p['batch'], shuffle=True)
        valid_loader = DataLoader(Subset(dataset, valid_indices), batch_size=p['batch'], shuffle=True)
        self.fc = _edges(self.features).to(self.device)
        self.tc = _edges(p['slide_win'], temporal=True).to(self.device)
        self.model = STGAT(self.features, p['slide_win'], self.features,
                           kernel_size=p['kernel_size'], layer_numb=p['layer_numb'],
                           lstm_n_layers=p['lstm_n_layers'], lstm_hid_dim=p['lstm_hid_dim'],
                           recon_n_layers=p['recon_n_layers'], recon_hid_dim=p['recon_hid_dim'],
                           dropout=p['dropout'], alpha=p['alpha']).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=p['lr'])
        criterion = torch.nn.MSELoss()
        best, stale = None, 0
        epochs = int(p['epoch'])
        for epoch in range(1, epochs + 1):
            self.model.train()
            for x, _ in progress_iter(train_loader, 'training', unit='batch', total=len(train_loader),
                                      device=self.device, epoch=epoch, epochs=epochs):
                x = x.to(self.device)
                optimizer.zero_grad()
                loss = torch.sqrt(criterion(x, self.model(x, self.fc, self.tc)))
                loss.backward()
                optimizer.step()
            self.model.eval()
            losses = []
            with torch.no_grad():
                for x, _ in progress_iter(valid_loader, 'validation', unit='batch', total=len(valid_loader),
                                          device=self.device, epoch=epoch, epochs=epochs):
                    x = x.to(self.device)
                    losses.append(torch.sqrt(criterion(x, self.model(x, self.fc, self.tc))).item())
            val = float(np.mean(losses))
            if best is None or val <= best - 0.00001:
                best, stale = val, 0
            else:
                stale += 1
                if stale >= 10:
                    break

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('Train STGAT_MAD before scoring')
        values = _array(tsData.test, self.features)
        if self.scaler is not None and len(values):
            report_progress('transform test data', device=self.device)
            values = self.scaler.transform(values)
            report_progress('test data transformed', device=self.device)
        window = int(self.params['slide_win'])
        self.score = np.zeros(len(values), dtype=np.float64)
        if len(values) <= window:
            return
        loader = DataLoader(_Windows(values, window, 1), batch_size=self.params['batch'], shuffle=False)
        errors = []
        self.model.eval()
        with torch.no_grad():
            for x, y in progress_iter(loader, 'test reconstruction', unit='batch', total=len(loader), device=self.device):
                x, y = x.to(self.device), y.to(self.device)
                shifted = torch.cat((x[:, 1:, :], y.unsqueeze(1)), dim=1)
                recon = self.model(shifted, self.fc, self.tc)[:, -1, :]
                errors.append(torch.abs(recon - y).cpu().numpy())
        report_progress('calculate anomaly scores', device=self.device)
        errors = np.concatenate(errors, axis=0)
        if self.params['scale_scores']:
            q75, q25 = np.percentile(errors, [75, 25], axis=0)
            errors = np.abs((errors - np.median(errors, axis=0)) / (1 + q75 - q25))
        self.score[window:] = errors.mean(axis=1)
        report_progress('anomaly scores calculated', device=self.device)

    def anomaly_score(self):
        return self.score
