"""EasyTSAD integration of the official CAE-Ensemble model.

The upstream training entrypoint mixes fitting with test-label metrics.  We load
its model classes and reproduce the optimization loop without that metric code.
"""
import ast
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _upstream_classes(device):
    # Import only the model definitions: the upstream script imports database,
    # plotting and dataset tools and sets process-wide seeds at import time.
    path = Path(__file__).parent / 'upstream' / 'cae_ensemble.py'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    names = {'Encoder', 'Decoder', 'DiversityLoss', 'CAE'}
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    if len(nodes) != len(names):
        raise RuntimeError('Upstream CAE model definitions are incomplete')
    namespace = {'torch': torch, 'nn': nn, 'F': F, 'math': math,
                 'os': os, 'Path': Path, 'device': device}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['CAE'], namespace['DiversityLoss']


def _array(values, name, channels=None, allow_empty=False):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] == 0 or (not allow_empty and len(x) == 0):
        raise ValueError(f'{name} must be a nonempty time-by-channel array')
    if channels is not None and x.shape[1] != channels:
        raise ValueError(f'{name} channel count differs from training')
    if not np.isfinite(x).all():
        raise ValueError(f'{name} contains non-finite values')
    return x


class CAE_Ensemble(BaseMethod):
    def __init__(self, params):
        self.p = dict(params)
        self.window = int(self.p.get('rolling_size', 32))
        self.batch_size = int(self.p.get('batch_size', 64))
        self.epochs = int(self.p.get('epochs', 50))
        self.members = int(self.p.get('ensemble_members', 8)) if self.p.get('ensemble', True) else 1
        if min(self.window, self.batch_size, self.epochs, self.members) < 1:
            raise ValueError('window, batch size, epochs and ensemble members must be positive')
        if not self.p.get('preprocessing', True) or not self.p.get('use_overlapping', True):
            raise ValueError('CAE_Ensemble supports overlapping window preprocessing only')
        if self.p.get('loss_function', 'mse').lower() != 'mse':
            raise ValueError('CAE_Ensemble supports the upstream MSE loss only')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.score = None
        self.model = None

    def _windows(self, x):
        if len(x) < self.window:
            x = np.concatenate((np.repeat(x[:1], self.window - len(x), axis=0), x), axis=0)
        indices = np.arange(len(x) - self.window + 1)[:, None] + np.arange(self.window)
        return np.asarray(x[indices], dtype=np.float32)

    def _loader(self, windows):
        return DataLoader(TensorDataset(torch.from_numpy(windows)), batch_size=self.batch_size, shuffle=False, drop_last=False)

    def _reconstruct(self, windows, step):
        loader = self._loader(windows)
        results = []
        self.model.eval()
        with torch.no_grad():
            for (batch,) in progress_iter(loader, step, unit='batch', total=len(loader), device=self.device):
                results.append(self.model(batch.to(self.device)).detach())
        return torch.cat(results, dim=0)

    def _points(self, reconstruction):
        a = reconstruction.detach().cpu().numpy()
        if self.p.get('use_last_point', True):
            return a[:, -1, :]
        # Reverse upstream unroll_window_3D to restore chronological order.
        return np.stack([np.array([a[:, :, c].diagonal(i).mean()
                                   for i in range(-a.shape[0] + 1, a.shape[1])])[::-1]
                         for c in range(a.shape[2])], axis=1)

    def train_valid_phase(self, tsTrain):
        train = _array(tsTrain.train, 'train')
        self.channels = train.shape[1]
        report_progress('fit input scaler', device=self.device)
        self.input_scaler = MinMaxScaler().fit(train)
        report_progress('fit input scaler complete', device=self.device)
        scaled = self.input_scaler.transform(train)
        windows = self._windows(scaled)
        loader = self._loader(windows)
        seed = int(self.p.get('seed', 0))
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        model_cls, diversity_cls = _upstream_classes(self.device)
        cfg = dict(dataset=0, x_dim=self.channels, h_dim=self.p.get('h_dim', 64),
                   preprocessing=True, use_overlapping=True, use_last_point=self.p.get('use_last_point', True),
                   rolling_size=self.window, epochs=self.epochs, milestone_epochs=self.p.get('milestone_epochs', 50),
                   lr=self.p.get('lr', .001), gamma=self.p.get('gamma', .95), batch_size=self.batch_size,
                   weight_decay=self.p.get('weight_decay', 1e-8), early_stopping=self.p.get('early_stopping', False),
                   loss_function='mse', display_epoch=self.p.get('display_epoch', 5),
                   use_clip_norm=self.p.get('use_clip_norm', True), gradient_clip_norm=self.p.get('gradient_clip_norm', 10.),
                   dropout=self.p.get('dropout', .2), continue_training=False, robustness=False,
                   validation=0, pid=0, save_model=False, load_model=False)
        self.model = model_cls('series', SimpleNamespace(**cfg)).to(self.device)
        outputs = []
        for member in range(self.members):
            if member > 1:
                parameters = list(self.model.parameters())
                selected = random.sample(range(1, len(parameters)), math.floor(len(parameters) * float(self.p.get('beta_transfer', .8))))
                for i, parameter in enumerate(parameters, 1):
                    parameter.requires_grad = i in selected
            criterion = nn.MSELoss() if not outputs else diversity_cls(outputs, self.p.get('diversity_factor', .7))
            optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg['milestone_epochs'], gamma=cfg['gamma'])
            self.model.train()
            losses = []
            for epoch in range(self.epochs):
                epoch_losses = []
                step = f'fit member {member + 1}/{self.members}'
                for i, (batch,) in enumerate(progress_iter(loader, step, unit='batch', total=len(loader), device=self.device, epoch=epoch + 1, epochs=self.epochs)):
                    batch = batch.to(self.device)
                    optimizer.zero_grad()
                    result = self.model(batch)
                    loss = criterion(result, batch) if not outputs else criterion(result, batch, i, self.batch_size)
                    loss.backward()
                    if cfg['use_clip_norm']:
                        nn.utils.clip_grad_norm_(self.model.parameters(), cfg['gradient_clip_norm'])
                    optimizer.step()
                    scheduler.step()
                    epoch_losses.append(loss.item())
                losses.append(float(np.mean(epoch_losses)))
                # The upstream monitoring code switches to eval at epoch zero
                # and does not restore training mode during this member.
                if epoch % int(cfg['display_epoch']) == 0:
                    self.model.eval()
                if cfg['early_stopping'] and epoch > 1 and abs(losses[-1] - losses[-2]) < 1e-7:
                    break
            recon = self._reconstruct(windows, f'reconstruct training member {member + 1}/{self.members}')
            outputs.append(SimpleNamespace(train_means=recon))
        points = self._points(recon)
        if self.p.get('use_last_point', True):
            original = scaled[-len(points):] if len(train) >= self.window else scaled[-1:]
        else:
            points = points[-len(train):]
            original = scaled
        report_progress('fit score scalers', device=self.device)
        self.original_scaler = StandardScaler().fit(original)
        self.reconstruction_scaler = StandardScaler().fit(points)
        report_progress('fit score scalers complete', device=self.device)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('train_valid_phase must run before test_phase')
        test = _array(tsData.test, 'test', self.channels, allow_empty=True)
        if len(test) == 0:
            self.score = np.empty(0, dtype=np.float64)
            return
        scaled = self.input_scaler.transform(test)
        reconstruction = self._points(self._reconstruct(self._windows(scaled), 'score reconstruction'))
        if self.p.get('use_last_point', True):
            original = scaled[-len(reconstruction):]
        else:
            reconstruction = reconstruction[-len(test):]
            original = scaled
        report_progress('calculate anomaly scores', device=self.device)
        residual = self.original_scaler.transform(original) - self.reconstruction_scaler.transform(reconstruction)
        scores = np.square(np.sum(residual, axis=1))
        if not np.isfinite(scores).all():
            raise ValueError('CAE_Ensemble produced non-finite anomaly scores')
        if len(scores) < len(test):
            scores = np.pad(scores, (len(test) - len(scores), 0), mode='edge')
        self.score = scores
        report_progress('calculate anomaly scores complete', device=self.device)

    def anomaly_score(self):
        return self.score
