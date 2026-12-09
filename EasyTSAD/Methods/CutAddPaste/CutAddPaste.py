"""EasyTSAD interface for the official CutAddPaste IOps configuration.

The default upstream profile trains for a fixed number of epochs. Its broken
validation split uses test labels; this adapter retains all training windows
and never uses test data during fitting. Window scores are repeated by stride,
with the final score extended to cover the otherwise unscored test tail.
"""
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter
from .upstream.dataloader.generate_negative import cut_add_paste_outlier
from .upstream.models.CutAddPaste.network.model import base_Model


class CutAddPaste(BaseMethod):
    def __init__(self, params):
        defaults = dict(kernel_size=4, stride=1, final_out_channels=32,
                        project=2, dropout=0.45, window_size=32, time_step=32,
                        num_epoch=300, beta1=0.9, beta2=0.99, lr=0.0001,
                        weight=0.0005, drop_last=False, batch_size=512,
                        trend_rate=1.0, rate=0.6, cut_rate=9, seed=4)
        defaults.update(params)
        self.cfg = SimpleNamespace(**defaults)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scores = None
        c = self.cfg
        if c.window_size < 1 or not 0 < c.time_step <= c.window_size:
            raise ValueError('Require window_size > 0 and 0 < time_step <= window_size')
        if not 0 <= c.rate <= 1:
            raise ValueError('The adapter supports augmentation rates between 0 and 1')
        if not 0 < c.cut_rate <= c.window_size or c.batch_size < 2:
            raise ValueError('Require 0 < cut_rate <= window_size and batch_size >= 2')

    @staticmethod
    def _array(values):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError('Expected a finite time-major univariate or multivariate array')
        return x

    def _windows(self, x):
        c = self.cfg
        if len(x) < c.window_size:
            raise ValueError('Series is shorter than the configured window_size')
        return np.stack([x[i:i + c.window_size]
                         for i in range(0, len(x) - c.window_size + 1, c.time_step)])

    def train_valid_phase(self, tsTrain):
        c = self.cfg
        random.seed(c.seed)
        np.random.seed(c.seed)
        torch.manual_seed(c.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(c.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        x = self._array(tsTrain.train)
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        windows = self._windows((x - self.mean) / self.scale)
        c.input_channels = x.shape[1]
        c.dim = x.shape[1]
        # Compute the temporal output length of the official convolution blocks.
        length = (c.window_size + 2 * (c.kernel_size // 2) - c.kernel_size) // c.stride + 1
        length = (length + 2 - 2) // 2 + 1
        for _ in range(2):
            length = length + 1
            length = (length + 2 - 2) // 2 + 1
        c.features_len = length
        self.model = base_Model(c, self.device).to(self.device)

        labels = getattr(tsTrain, 'train_label', None)
        if labels is None:
            y = np.zeros(len(windows), dtype=np.int64)
        else:
            labels = np.asarray(labels)
            if len(labels) != len(x):
                raise ValueError('Training labels must match the training series length')
            y = np.array([np.any(labels[i:i + c.time_step] != 0)
                          for i in range(0, len(x) - c.window_size + 1, c.time_step)], dtype=np.int64)
        # Upstream mutates the entire copied window array before selecting the
        # first floor(rate*N) augmented examples in random order.
        if c.rate:
            augmented = cut_add_paste_outlier(windows.copy(), c)
            count = int(c.rate * len(windows))
            selected = random.sample(range(count), count)
            windows = np.concatenate((windows, augmented[selected]), axis=0)
            y = np.concatenate((y, np.ones(count, dtype=np.int64)))
        if len(windows) < 2:
            raise ValueError('Training needs at least two windows for batch normalization')
        dataset = TensorDataset(torch.from_numpy(windows.transpose(0, 2, 1).copy()).float(),
                                torch.from_numpy(y))
        batch_size = c.batch_size
        # BatchNorm in the upstream projection head cannot train on a singleton.
        if not c.drop_last and len(dataset) % batch_size == 1:
            batch_size += 1
        if c.drop_last and len(dataset) < batch_size:
            raise ValueError('drop_last would discard every training window')
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            drop_last=c.drop_last, num_workers=0)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=c.lr,
                                     betas=(c.beta1, c.beta2), weight_decay=c.weight)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')
        for epoch in range(1, c.num_epoch + 1):
            self.model.train()
            losses = []
            for batch, target in progress_iter(
                loader, "fit", unit="batch", epoch=epoch, epochs=c.num_epoch
            ):
                batch, target = batch.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(self.model(batch), target)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            scheduler.step(float(np.mean(losses)))

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('Train CutAddPaste before scoring')
        x = self._array(tsData.test)
        if x.shape[1] != len(self.mean):
            raise ValueError('Test and training channel counts differ')
        windows = self._windows((x - self.mean) / self.scale)
        inputs = torch.from_numpy(windows.transpose(0, 2, 1).copy()).float()
        loader = DataLoader(inputs, batch_size=self.cfg.batch_size, shuffle=False, num_workers=0)
        self.model.eval()
        scores = []
        with torch.no_grad():
            for batch in progress_iter(loader, "score_windows", unit="batch"):
                scores.append(torch.softmax(self.model(batch.to(self.device)), dim=1)[:, 1].cpu().numpy())
        scores = np.repeat(np.concatenate(scores), self.cfg.time_step)
        self.scores = np.pad(scores, (0, len(x) - len(scores)), mode='edge')

    def anomaly_score(self):
        return self.scores
