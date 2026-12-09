"""EasyTSAD adapter for the official NeuTraL-AD sequence model."""
import copy
import random
from collections import deque

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter
from .upstream.models.Losses import DCL
from .upstream.models.NeutralAD import SeqNeutralAD
from .upstream.models.SeqNets import SeqNets


class _Windows(Dataset):
    def __init__(self, values, length):
        self.values = values
        self.length = length

    def __len__(self):
        return len(self.values) - self.length + 1

    def __getitem__(self, index):
        return torch.from_numpy(self.values[index:index + self.length].T.copy())


def _series(values, name, channels=None):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise ValueError(f"{name} must be a nonempty [time] or [time, channels] array")
    if channels is not None and values.shape[1] != channels:
        raise ValueError(f"{name} channel count differs from training")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return values


class NeuTraL_AD(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.length = int(self.params.get('x_length', 51))
        self.epochs = int(self.params.get('training_epochs', 100))
        if self.length < 2 or self.epochs < 1:
            raise ValueError('x_length must be at least 2 and training_epochs positive')
        if int(self.params.get('num_trans', 11)) < 2:
            raise ValueError('DCL requires at least two transformations')
        if int(self.params.get('stride', 1)) != 1:
            raise ValueError('only stride-one windows are supported')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scores = None

    def train_valid_phase(self, tsTrain):
        self.model = None
        self.scores = None
        train = _series(tsTrain.train, 'train')
        self.channels = train.shape[1]
        if len(train) < self.length:
            raise ValueError('training series must contain at least one complete window')
        train_windows = _Windows(train, self.length)
        batch_size = int(self.params.get('batch_size', max(1, len(train_windows) // 4)))
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.batch_size = batch_size
        loader = DataLoader(train_windows, batch_size=batch_size,
                            shuffle=self.params.get('shuffle', True),
                            drop_last=len(train_windows) > batch_size)
        valid_loader = None
        raw_valid = getattr(tsTrain, 'valid', None)
        if raw_valid is not None and not np.shares_memory(np.asarray(tsTrain.train), np.asarray(raw_valid)):
            valid = _series(raw_valid, 'valid', self.channels)
            if len(valid) >= self.length:
                valid_loader = DataLoader(_Windows(valid, self.length), batch_size=batch_size)
        use_train_loss = self.params.get('use_train_loss', True)
        if not use_train_loss and valid_loader is None:
            raise ValueError('validation-based stopping requires a separate validation split with a complete window')

        seed = int(self.params.get('seed', 41))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        config = dict(x_length=self.length, latent_dim=64, enc_hdim=32,
                      enc_nlayers=6, num_trans=11, trans_nlayers=5,
                      trans_type='mul', enc_bias=False, batch_norm=False)
        config.update({key: self.params[key] for key in config if key in self.params})
        config['device'] = self.device
        self.model = SeqNeutralAD(SeqNets(), self.channels, config).to(self.device)
        loss_fn = DCL(float(self.params.get('loss_temp', 0.1)))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.params.get('learning_rate', 0.001)),
                                     weight_decay=float(self.params.get('l2', 0.00001)))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(self.params.get('scheduler_step_size', 100)),
                                                     gamma=float(self.params.get('scheduler_gamma', 0.5)))
        best, best_state, stale = float('inf'), None, 0
        patience = int(self.params.get('patience', 100))
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_sum = 0.0
            for batch in progress_iter(loader, 'fit', unit='batch', device=self.device, epoch=epoch, epochs=self.epochs):
                optimizer.zero_grad()
                if len(batch) > 65535:
                    if config['batch_norm']:
                        raise ValueError('oversized NeuTraL-AD batches cannot be split with batch normalization enabled')
                    pending = deque()
                    for piece in batch.split(5000):
                        losses = loss_fn(self.model(piece))
                        if not torch.isfinite(losses).all():
                            raise FloatingPointError('non-finite NeuTraL-AD training loss')
                        train_sum += losses.detach().sum().item()
                        pending.append(losses.sum() / len(batch))
                        if len(pending) >= 4:
                            pending.popleft().backward()
                    while pending:
                        pending.popleft().backward()
                else:
                    losses = loss_fn(self.model(batch))
                    loss = losses.mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError('non-finite NeuTraL-AD training loss')
                    loss.backward()
                    train_sum += losses.detach().sum().item()
                optimizer.step()
            # Match the upstream denominator, including any dropped remainder.
            train_loss = train_sum / len(train_windows)
            scheduler.step()
            val_loss = None
            if valid_loader is not None:
                self.model.eval()
                total = 0.0
                with torch.no_grad():
                    for batch in progress_iter(valid_loader, 'validate', unit='batch', device=self.device, epoch=epoch, epochs=self.epochs):
                        pieces = batch.split(5000) if len(batch) > 65535 else (batch,)
                        for piece in pieces:
                            losses = loss_fn(self.model(piece), eval=True)
                            if not torch.isfinite(losses).all():
                                raise FloatingPointError('non-finite NeuTraL-AD validation loss')
                            total += losses.sum().item()
                val_loss = total / len(valid_loader.dataset)
            # The official stopper starts after epoch five and uses training loss by default.
            if epoch > 5:
                criterion = train_loss if use_train_loss else val_loss
                if criterion <= best:
                    best, stale = criterion, 0
                    best_state = copy.deepcopy(self.model.state_dict())
                else:
                    stale += 1
                    if stale >= patience:
                        break
        if best_state is not None:
            self.model.load_state_dict(best_state)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('train_valid_phase must run before test_phase')
        self.scores = None
        test = _series(tsData.test, 'test', self.channels)
        n = len(test)
        if n < self.length:
            test = np.concatenate((np.repeat(test[:1], self.length - n, axis=0), test), axis=0)
        loader = DataLoader(_Windows(test, self.length), batch_size=self.batch_size, shuffle=False)
        loss_fn = DCL(float(self.params.get('loss_temp', 0.1)))
        self.model.eval()
        scores = []
        with torch.no_grad():
            for batch in progress_iter(loader, 'score', unit='batch', device=self.device):
                pieces = batch.split(5000) if len(batch) > 65535 else (batch,)
                for piece in pieces:
                    result = loss_fn(self.model(piece), eval=True)
                    if not torch.isfinite(result).all():
                        raise FloatingPointError('non-finite NeuTraL-AD anomaly score')
                    scores.append(result.cpu().numpy())
        windows = np.concatenate(scores)
        if n < self.length:
            self.scores = np.repeat(windows[0], n)
        else:
            self.scores = np.concatenate((np.repeat(windows[0], self.length - 1), windows))

    def anomaly_score(self):
        return self.scores
