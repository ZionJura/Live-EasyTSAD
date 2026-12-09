"""EasyTSAD adapter for the released Telemanom forecasting method.

Dense scores use the upstream smoothed errors, zero-fill the history and
extend the last error over the unforecast tail. Multivariate scores are the
mean of independently fitted target-channel errors.
"""
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


class _ForecastModel(nn.Module):
    def __init__(self, features, layers, dropout, horizon):
        super().__init__()
        self.first = nn.LSTM(features, layers[0], batch_first=True)
        self.second = nn.LSTM(layers[0], layers[1], batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(layers[1], horizon)
        # Keras LSTM defaults: Glorot input, orthogonal recurrent weights,
        # zero bias with a unit forget-gate bias.
        for layer in (self.first, self.second):
            nn.init.xavier_uniform_(layer.weight_ih_l0)
            nn.init.orthogonal_(layer.weight_hh_l0)
            nn.init.zeros_(layer.bias_ih_l0)
            nn.init.zeros_(layer.bias_hh_l0)
            hidden = layer.hidden_size
            with torch.no_grad():
                layer.bias_ih_l0[hidden:2 * hidden].fill_(1.0)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        x, _ = self.first(x)
        x = self.dropout(x)
        x, _ = self.second(x)
        return self.output(self.dropout(x[:, -1, :]))


class telemanom(BaseMethod):
    def __init__(self, params):
        self.params = params
        self.models = []
        self.score = None

    @staticmethod
    def _array(data):
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or not arr.shape[1] or not np.isfinite(arr).all():
            raise ValueError('telemanom expects a finite [time, features] array')
        return arr

    def _windows(self, arr, target, train):
        p = self.params
        length, horizon = int(p['l_s']), int(p['n_predictions'])
        n = len(arr) - length - horizon
        if length <= 0 or horizon <= 0 or n <= 0:
            raise ValueError('telemanom requires more than l_s + n_predictions timestamps')
        order = [target] + [i for i in range(arr.shape[1]) if i != target]
        arr = arr[:, order]
        data = np.array([arr[i:i + length + horizon] for i in range(n)])
        if train:
            np.random.shuffle(data)
        return data[:, :-horizon, :], data[:, -horizon:, 0]

    def train_valid_phase(self, tsTrain):
        p = self.params
        if not torch.cuda.is_available():
            raise RuntimeError('telemanom requires CUDA for PyTorch LSTM training')
        self.device = torch.device('cuda')
        if str(p['loss_metric']).lower() not in ('mse', 'mean_squared_error') or str(p['optimizer']).lower() != 'adam':
            raise ValueError('telemanom supports the upstream MSE loss and Adam optimizer')
        arr = self._array(tsTrain.train)
        self.models = []
        self.n_features = arr.shape[1]
        epochs = int(p['epochs'])
        batch_size = int(p['lstm_batch_size'])

        for target in progress_iter(range(self.n_features), 'fit channels', unit='channel', total=self.n_features, device=self.device):
            x, y = self._windows(arr, target, True)
            # Keras takes the final validation fraction before shuffling each epoch.
            n_train = int(len(x) * (1.0 - float(p['validation_split'])))
            if n_train < 1 or n_train >= len(x):
                raise ValueError('telemanom needs training and validation windows')
            train_data = TensorDataset(torch.from_numpy(x[:n_train].copy()), torch.from_numpy(y[:n_train].copy()))
            valid_data = TensorDataset(torch.from_numpy(x[n_train:].copy()), torch.from_numpy(y[n_train:].copy()))
            train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
            valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False)
            model = _ForecastModel(x.shape[2], [int(v) for v in p['layers']], float(p['dropout']), int(p['n_predictions'])).to(self.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
            criterion = nn.MSELoss()
            best = math.inf
            wait = 0
            for epoch in range(1, epochs + 1):
                model.train()
                for xb, yb in progress_iter(train_loader, f'fit batches channel {target}', unit='batch', total=len(train_loader), device=self.device, epoch=epoch, epochs=epochs):
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()
                model.eval()
                total_loss = 0.0
                with torch.no_grad():
                    for xb, yb in progress_iter(valid_loader, f'validation batches channel {target}', unit='batch', total=len(valid_loader), device=self.device, epoch=epoch, epochs=epochs):
                        xb, yb = xb.to(self.device), yb.to(self.device)
                        total_loss += criterion(model(xb), yb).item() * len(xb)
                val_loss = total_loss / len(valid_data)
                if val_loss < best - float(p['min_delta']):
                    best = val_loss
                    wait = 0
                else:
                    wait += 1
                    if wait >= int(p['patience']):
                        break
            self.models.append(model)

    def test_phase(self, tsData):
        p = self.params
        arr = self._array(tsData.test)
        if not self.models or arr.shape[1] != self.n_features:
            raise ValueError('telemanom must be trained with the same feature count before scoring')
        batch_size = int(p['batch_size'])
        length = int(p['l_s'])
        horizon = int(p['n_predictions'])
        span = int(batch_size * int(p['window_size']) * float(p['smoothing_perc']))
        if batch_size <= 0 or span < 1:
            raise ValueError('telemanom requires positive batch_size and EWMA span')
        scores = []
        for target in progress_iter(range(self.n_features), 'score channels', unit='channel', total=self.n_features, device=self.device):
            x, y = self._windows(arr, target, False)
            # A short but valid stream is handled by the final batch alone.
            num_batches = max(0, int((len(y) - length) / batch_size))
            predictions = []
            model = self.models[target]
            model.eval()
            with torch.no_grad():
                for i in progress_iter(range(num_batches + 1), 'predict batches', unit='batch', total=num_batches + 1, device=self.device):
                    start = i * batch_size
                    end = len(y) if i == num_batches else (i + 1) * batch_size
                    report_progress('predict model', unit='batch', completed=i, total=num_batches + 1, device=self.device)
                    forecast = model(torch.from_numpy(x[start:end].copy()).to(self.device)).cpu().numpy()
                    report_progress('predict model', unit='batch', completed=i + 1, total=num_batches + 1, device=self.device)
                    for t in range(len(forecast)):
                        first = max(0, t - horizon)
                        predictions.append(np.flipud(forecast[first:t + 1]).diagonal()[0])
            if len(predictions) != len(y):
                raise ValueError('telemanom prediction and target lengths differ')
            errors = np.abs(np.asarray(predictions) - y[:, 0])
            smooth = pd.Series(errors).ewm(span=span).mean().to_numpy()
            smooth[:length] = np.mean(smooth[:2 * length])
            aligned = np.zeros(len(arr), dtype=float)
            aligned[length:length + len(smooth)] = smooth
            aligned[length + len(smooth):] = smooth[-1]
            if not np.isfinite(aligned).all():
                raise ValueError('telemanom produced non-finite scores')
            scores.append(aligned)
        self.score = np.mean(scores, axis=0)

    def anomaly_score(self):
        return self.score
