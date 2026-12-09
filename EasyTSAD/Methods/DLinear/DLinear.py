"""EasyTSAD adapter for TAB's DLinear reconstruction detector."""
import copy
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter
from .upstream.ts_benchmark.baselines.time_series_library.models.DLinear import DLinear as UpstreamDLinear


class _Windows(Dataset):
    def __init__(self, data, length, starts):
        self.data = np.asarray(data, dtype=np.float32)
        self.length = length
        self.starts = starts

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        return torch.from_numpy(self.data[start:start + self.length])


class DLinear(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.length = int(params.get('seq_len', 100))
        self.batch_size = int(params.get('batch_size', 128))
        self.epochs = int(params.get('num_epochs', 1))
        self.lr = float(params.get('lr', 0.0001))
        self.patience = int(params.get('patience', 3))
        self.moving_avg = int(params.get('moving_avg', 25))
        if self.length < 1 or self.batch_size < 1 or self.epochs < 1 or self.patience < 1:
            raise ValueError('seq_len, batch_size, num_epochs and patience must be positive')
        if self.moving_avg < 1 or self.moving_avg % 2 == 0:
            raise ValueError('moving_avg must be a positive odd number')
        if int(params.get('horizon', 0)) != 0:
            raise ValueError('DLinear anomaly reconstruction requires horizon=0')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler = StandardScaler()
        self._score = None

    @staticmethod
    def _array(data):
        data = np.asarray(data)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or data.shape[1] == 0:
            raise ValueError('expected time series of shape [time] or [time, channels]')
        if not np.isfinite(data).all():
            raise ValueError('DLinear requires finite input values')
        return data

    def train_valid_phase(self, tsTrain):
        data = self._array(tsTrain.train)
        if len(data) <= self.length:
            raise ValueError('DLinear requires at least seq_len + 1 training points for a training window and later validation')
        split = int(len(data) * float(self.params.get('train_ratio', 0.8)))
        if len(data) >= 2 * self.length:
            # Keep the upstream non-overlapping split whenever it can hold both windows.
            split = min(max(split, self.length), len(data) - self.length)
            valid_start = split
        else:
            # A short held-out segment uses past training points as context; every
            # validation window still ends after the training boundary.
            split = min(max(split, self.length), len(data) - 1)
            valid_start = split - self.length + 1
        self.channels = data.shape[1]
        self.scaler.fit(data[:split])
        train = self.scaler.transform(data[:split])
        valid = self.scaler.transform(data[valid_start:])
        train_loader = DataLoader(_Windows(train, self.length, range(len(train) - self.length + 1)), batch_size=self.batch_size, shuffle=True)
        valid_loader = DataLoader(_Windows(valid, self.length, range(len(valid) - self.length + 1)), batch_size=self.batch_size, shuffle=True)
        config = SimpleNamespace(task_name='anomaly_detection', seq_len=self.length, moving_avg=self.moving_avg, enc_in=self.channels)
        self.model = UpstreamDLinear(config, individual=bool(self.params.get('individual', False))).float().to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        best_loss = float('inf')
        best_state = None
        stale = 0
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch in progress_iter(train_loader, 'fit', unit='batch', device=self.device, epoch=epoch, epochs=self.epochs):
                batch = batch.to(self.device)
                optimizer.zero_grad()
                output = self.model(batch, None, None, None)
                loss = criterion(output, batch)
                loss.backward()
                optimizer.step()
            self.model.eval()
            losses = []
            with torch.no_grad():
                for batch in progress_iter(valid_loader, 'validate', unit='batch', device=self.device, epoch=epoch, epochs=self.epochs):
                    batch = batch.to(self.device)
                    output = self.model(batch, None, None, None)
                    losses.append(criterion(output, batch).item())
            val_loss = float(np.mean(losses))
            if best_state is None or val_loss <= best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
            if self.params.get('lradj', 'type1') == 'type1':
                for group in optimizer.param_groups:
                    group['lr'] = self.lr * (0.5 ** (epoch - 1))
            elif self.params.get('lradj') == 'type2':
                rates = {2: 5e-5, 4: 1e-5, 6: 1e-5, 8: 5e-6, 10: 1e-6, 15: 5e-7, 20: 1e-7}
                if epoch in rates:
                    for group in optimizer.param_groups:
                        group['lr'] = rates[epoch]
            else:
                raise ValueError('unsupported learning-rate schedule')
        self.model.load_state_dict(best_state)
        self._score = None

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('train_valid_phase must be called before test_phase')
        data = self._array(tsData.test)
        if data.shape[1] != self.channels:
            raise ValueError('test channel count differs from training')
        if len(data) < self.length:
            raise ValueError('DLinear scoring requires at least one full test window')
        data = self.scaler.transform(data)
        full, remainder = divmod(len(data), self.length)
        starts = list(range(0, full * self.length, self.length))
        if remainder:
            starts.append(len(data) - self.length)
        loader = DataLoader(_Windows(data, self.length, starts), batch_size=self.batch_size, shuffle=False)
        self.model.eval()
        scores = []
        with torch.no_grad():
            for batch in progress_iter(loader, 'score', unit='batch', device=self.device):
                batch = batch.to(self.device)
                output = self.model(batch, None, None, None)
                scores.append(((batch - output) ** 2).mean(dim=-1).cpu().numpy())
        windows = np.concatenate(scores, axis=0)
        self._score = windows[:full].reshape(-1)
        if remainder:
            self._score = np.concatenate((self._score, windows[-1, -remainder:]))

    def anomaly_score(self):
        return self._score
