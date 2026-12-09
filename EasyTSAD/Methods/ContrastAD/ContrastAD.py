"""EasyTSAD integration of the official ContrastAD model and loss.

Scores are computed on non-overlapping windows and broadcast to timestamps.
The final window and batch are padded by repeating their last real element.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.model.experiment import Experiment_runner
from .upstream.model.contrastive_loss import contrastive_loss_func_new


_DEFAULTS = dict(window_size=100, hidden_dim=80, num_layers=3, dropout_rate=0.2,
                 direction=2, encoder='cpc', lr=0.001, batch_size=128, epochs=50,
                 tcn_kernel_size=5, val_percentage=0.2, temperature=0.2,
                 latent_augmentation=0, seed=42, spike_scope='global', spike_lambda=5,
                 spike_locality=5, noise_lambda=0.2, reset_eps=0.25, scale_lambda=0.8,
                 transformation_mode='all', positive_transformation='add_noise',
                 negative_transformation='spike;shuffle;trend;scale', minmax_normalize=False)


def _series(data):
    values = np.asarray(data, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError('ContrastAD requires finite [time] or [time, channels] data')
    return values


class ContrastAD(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.config = dict(_DEFAULTS)
        self.config.update(params)
        self.window = int(self.config['window_size'])
        self.batch_size = int(self.config['batch_size'])
        self.epochs = int(self.config['epochs'])
        if min(self.window, self.batch_size, self.epochs) < 1:
            raise ValueError('ContrastAD window_size, batch_size and epochs must be positive')
        if not 0 < float(self.config['val_percentage']) < 1:
            raise ValueError('ContrastAD val_percentage must be between 0 and 1')
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scores = None

    def _loss(self, batch, score=False):
        # The upstream LSTM initializes its hidden state using a stored batch size.
        if self.config['encoder'] == 'lstm':
            self.model.encoder_model.batch_size = len(batch)
        negative, positive = self.runner._augmentation(batch.float(), None)

        def encode(x):
            result = self.model(x.float().to(self.device))
            # LSTM's unrestricted squeeze removes the singleton batch axis.
            if result.ndim == 1 and len(x) == 1:
                result = result.unsqueeze(0)
            return result

        embedding = encode(batch)
        negatives = [encode(x) for x in negative]
        positives = [encode(x) for x in positive]
        return contrastive_loss_func_new(embedding, negatives, positives,
            temperature=self.runner.temperature, seed=self.runner.seed,
            latent_augmentation=self.runner.latent_augmentation,
            type='anomaly_score' if score else 'training_loss')

    def train_valid_phase(self, tsTrain):
        self.model = None
        self.scores = None
        train = _series(tsTrain.train)
        if not len(train):
            raise ValueError('ContrastAD requires nonempty training data')
        self.channels = train.shape[1]
        self.minimum = self.scale = None
        if self.config['minmax_normalize']:
            report_progress('fit_minmax', device=self.device)
            self.minimum = train.min(axis=0)
            self.scale = train.max(axis=0) - self.minimum
            self.scale[self.scale == 0] = 1
            train = (train - self.minimum) / self.scale
        self.config['input_size'] = self.channels
        self.runner = Experiment_runner(None, self.config, 0)
        report_progress('prepare_training_windows', device=self.device)
        windows = [train[i:i + self.window] for i in range(0, len(train) - self.window + 1, self.window)]
        np.random.seed(self.runner.seed)
        indices = np.random.permutation(len(windows))
        if len(windows) < 2:
            raise ValueError('ContrastAD requires at least two complete training windows '
                             f'for nonempty training and validation splits; got {len(windows)}')
        # Preserve the upstream split whenever it is nonempty on both sides.
        split = min(len(windows) - 1, max(1, int(self.runner.val_percentage * len(windows))))
        train_loader = DataLoader(windows, batch_size=self.batch_size, drop_last=False,
                                  sampler=SubsetRandomSampler(indices[:-split]), pin_memory=True)
        val_loader = DataLoader(windows, batch_size=self.batch_size, drop_last=False,
                                sampler=SubsetRandomSampler(indices[-split:]), pin_memory=True)
        self.model = self.runner._load_model()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.runner.lr)
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch in progress_iter(train_loader, 'fit', unit='batch', total=len(train_loader),
                                       device=self.device, epoch=epoch, epochs=self.epochs):
                optimizer.zero_grad()
                loss = self._loss(batch)
                loss.backward()
                optimizer.step()
            self.model.eval()
            with torch.no_grad():
                for batch in progress_iter(val_loader, 'validate', unit='batch', total=len(val_loader),
                                           device=self.device, epoch=epoch, epochs=self.epochs):
                    self._loss(batch)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('ContrastAD must be trained before scoring')
        self.scores = None
        test = _series(tsData.test)
        if test.shape[1] != self.channels:
            raise ValueError('ContrastAD test channel count differs from training')
        if len(test) == 0:
            self.scores = np.empty(0, dtype=float)
            return
        if self.minimum is not None:
            test = (test - self.minimum) / self.scale
        report_progress('prepare_scoring_windows', device=self.device)
        count = (len(test) + self.window - 1) // self.window
        pad = count * self.window - len(test)
        if pad:
            test = np.concatenate((test, np.repeat(test[-1:], pad, axis=0)))
        windows = test.reshape(count, self.window, self.channels)
        extra = (-count) % self.batch_size
        if extra:
            windows = np.concatenate((windows, np.repeat(windows[-1:], extra, axis=0)))
        loader = DataLoader(windows, batch_size=self.batch_size, drop_last=True, pin_memory=True)
        self.model.eval()
        parts = []
        with torch.no_grad():
            for batch in progress_iter(loader, 'score', unit='batch', total=len(loader), device=self.device):
                parts.append(self._loss(batch, score=True).cpu().numpy())
        window_scores = np.concatenate(parts)[:count]
        self.scores = np.repeat(window_scores, self.window)[:len(tsData.test)].astype(float)
        if not np.isfinite(self.scores).all():
            self.scores = None
            raise ValueError('ContrastAD produced nonfinite anomaly scores')

    def anomaly_score(self):
        return self.scores
