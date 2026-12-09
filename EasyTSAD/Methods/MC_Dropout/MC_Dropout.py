"""EasyTSAD adapter for the official MC-dropout Bayesian LSTM."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import MinMaxScaler

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


class _BayesianLSTM(nn.Module):
    def __init__(self, features, sizes, layers, dropout, internal_dropout):
        super().__init__()
        self.lstm1 = nn.LSTM(features, sizes[0], num_layers=layers, batch_first=True,
                             dropout=internal_dropout if layers > 1 else 0.0)
        self.lstm2 = nn.LSTM(sizes[0], sizes[1], num_layers=layers, batch_first=True,
                             dropout=internal_dropout if layers > 1 else 0.0)
        self.fc = nn.Linear(sizes[1], 1)
        self.dropout = dropout

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = F.dropout(x, p=self.dropout, training=True)
        x, _ = self.lstm2(x)
        x = F.dropout(x, p=self.dropout, training=True)
        return self.fc(x[:, -1, :]).reshape(-1)


class MC_Dropout(BaseMethod):
    def __init__(self, params):
        self.params = params
        self.window = int(params.get('window_size', 10))
        self.stride = int(params.get('stride', 1))
        self.features = params.get('input_features', ['index', 'hour_of_day', 'value'])
        self.batch_size = int(params.get('batch_size', 128))
        self.epochs = int(params.get('epochs', 300))
        self.mc_samples = int(params.get('mc_samples', 2))
        if self.window < 1 or self.stride < 1 or self.batch_size < 1 or self.epochs < 1 or self.mc_samples < 2:
            raise ValueError('window_size, stride, batch_size and epochs must be positive; mc_samples must be at least 2')
        if not self.features or self.features[-1] != 'value' or any(f not in ('index', 'hour_of_day', 'value') for f in self.features):
            raise ValueError('input_features must use index, hour_of_day, value and end in value')
        self.model = None
        self.score = None

    @staticmethod
    def _values(data, name):
        x = np.asarray(data, dtype=np.float64)
        if x.ndim == 2 and x.shape[1] == 1:
            x = x[:, 0]
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError(f'{name} must be a finite univariate series')
        return x

    def _features(self, values, start):
        index = np.arange(start, start + len(values), dtype=np.float64)
        columns = {'index': index, 'hour_of_day': np.full(len(values), (1022819200 // 3600) % 24), 'value': values}
        return np.column_stack([columns[f] for f in self.features])

    def _windows(self, features):
        n = len(features) - self.window
        if n <= 0:
            return None, None
        x = np.stack([features[i:i + self.window:self.stride] for i in range(n)])
        return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(features[self.window:, -1], dtype=torch.float32)

    def train_valid_phase(self, tsTrain):
        train = self._values(tsTrain.train, 'train')
        valid = self._values(tsTrain.valid, 'valid')
        if len(train) <= self.window:
            raise ValueError('training series must contain at least window_size + 1 points')
        same = tsTrain.valid is tsTrain.train or np.shares_memory(np.asarray(tsTrain.valid), np.asarray(tsTrain.train)) and len(valid) == len(train)
        self.test_start = len(train) if same else len(train) + len(valid)
        self.feature_scaler = MinMaxScaler().fit(self._features(train, 0))
        self.target_scaler = MinMaxScaler().fit(train.reshape(-1, 1))
        x, y = self._windows(self.feature_scaler.transform(self._features(train, 0)))
        vx, vy = self._windows(self.feature_scaler.transform(self._features(valid, 0 if same else len(train)))) if len(valid) > self.window else (None, None)
        torch.manual_seed(int(self.params.get('seed', 42)))
        self.model = _BayesianLSTM(len(self.features), self.params.get('hidden_sizes', [128, 32]),
                                   int(self.params.get('lstm_layers_per_stage', 2)),
                                   float(self.params.get('dropout', 0.5)),
                                   float(self.params.get('lstm_internal_dropout', 0.0)))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.params.get('learning_rate', 0.01)))
        loss_fn = nn.MSELoss()
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            starts = range(0, len(x), self.batch_size)
            for start in progress_iter(starts, 'train', unit='batch', total=len(starts), device='cpu', epoch=epoch, epochs=self.epochs):
                optimizer.zero_grad()
                loss = loss_fn(self.model(x[start:start+self.batch_size]), y[start:start+self.batch_size])
                loss.backward()
                optimizer.step()
            if vx is not None:
                self.model.eval()
                starts = range(0, len(vx), self.batch_size)
                with torch.no_grad():
                    for start in progress_iter(starts, 'validation', unit='batch', total=len(starts), device='cpu', epoch=epoch, epochs=self.epochs):
                        loss_fn(self.model(vx[start:start+self.batch_size]), vy[start:start+self.batch_size])

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('train_valid_phase must be called before test_phase')
        values = self._values(tsData.test, 'test')
        if len(values) <= self.window:
            raise ValueError('test series must contain at least window_size + 1 points')
        x, _ = self._windows(self.feature_scaler.transform(self._features(values, self.test_start)))
        self.model.eval()
        predictions = []
        with torch.no_grad():
            for _ in progress_iter(range(self.mc_samples), 'stochastic forecast', unit='sample', total=self.mc_samples, device='cpu'):
                # One upstream predict call covers the complete test-window array.
                report_progress('forecast model call start', device='cpu')
                pred = self.model(x).cpu().numpy()
                report_progress('forecast model call complete', device='cpu')
                predictions.append(self.target_scaler.inverse_transform(pred.reshape(-1, 1)).ravel())
        predictions = np.asarray(predictions)
        if not np.isfinite(predictions).all():
            raise ValueError('nonfinite stochastic forecasts')
        mean = predictions.mean(axis=0)
        sigma = predictions.std(axis=0, ddof=1)
        smooth = mean.copy()
        gamma = float(self.params.get('smoothing_gamma', 0.1))
        beta = float(self.params.get('smoothing_beta', 0.1))
        if len(mean) > 2:
            smooth[:-2] = (mean[:-2] + gamma * mean[1:-1] + beta * mean[2:]) / (1 + gamma + beta)
        scores = np.abs(values[self.window:] - smooth) - float(self.params.get('uncertainty_multiplier', 15.0)) * sigma
        self.score = np.concatenate((np.full(self.window, scores[0]), scores))
        if not np.isfinite(self.score).all():
            raise ValueError('nonfinite anomaly scores')

    def anomaly_score(self):
        return self.score
