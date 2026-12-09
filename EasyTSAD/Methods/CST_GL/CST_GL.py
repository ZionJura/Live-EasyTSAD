"""EasyTSAD adapter for the official CST-GL forecaster and PCA detector."""
import copy
import math
import types
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _upstream_module(name, replacements=()):
    # The repository uses script-local absolute imports. Resolve them as package
    # imports without inserting generic names such as 'util' into sys.modules.
    path = Path(__file__).parent / 'upstream' / (name + '.py')
    source = path.read_text(encoding='utf-8')
    for old, new in replacements:
        source = source.replace(old, new)
    module = types.ModuleType(__package__ + '.upstream.' + name)
    module.__file__ = str(path)
    module.__package__ = __package__ + '.upstream'
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


# Resolve upstream dependencies through their own package instead of global names.
from .upstream import layer as _layer
from .upstream import util as _util
_mtcl = _upstream_module('mtcl', [('from layer import *', 'from .layer import *')])
# mtcl itself must be registered for the relative import in stgnn.
import sys
sys.modules.setdefault(__package__ + '.upstream.mtcl', _mtcl)
_stgnn = _upstream_module('stgnn', [('from layer import *', 'from .layer import *'),
                                    ('from mtcl import graph_constructor', 'from .mtcl import graph_constructor')])
sys.modules.setdefault(__package__ + '.upstream.stgnn', _stgnn)
_trainer = _upstream_module('trainer', [('from stgnn import *', 'from .stgnn import *'),
                                        ('import util', 'from . import util')])


class _Scaler:
    def __init__(self, mean, std):
        self.mean, self.std = mean, std

    def inverse_transform(self, x):
        return x * self.std + self.mean


class CST_GL(BaseMethod):
    def __init__(self, params):
        self.p = dict(params)
        self.device = torch.device(self.p.get('device', 'cuda:0' if torch.cuda.is_available() else 'cpu'))
        self.score = None

    @staticmethod
    def _data(values, name, channels=None):
        x = np.asarray(values, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] < 2 or len(x) == 0:
            raise ValueError(f'{name} must be a nonempty multivariate [time, channels] array')
        if channels is not None and x.shape[1] != channels:
            raise ValueError(f'{name} channel count differs from training')
        if not np.isfinite(x).all():
            raise ValueError(f'{name} contains nonfinite values')
        return x

    def _windows(self, data, start, stop):
        w = self.w
        if start < w or stop <= start:
            raise ValueError('insufficient history or empty target split for CST-GL')
        # [sample, 1, channel, time], with targets at the corresponding indices.
        x = np.stack([data[t-w:t].T for t in range(start, stop)])[:, None, :, :]
        return x, data[start:stop]

    def _batch(self, x, y, indices):
        bx = torch.as_tensor((x[indices] - self.mean) / self.std, dtype=torch.float32, device=self.device)
        by = torch.as_tensor(y[indices, :, None], dtype=torch.float32, device=self.device)
        return bx, by

    def _indices(self, n, shuffle=False):
        # Upstream pads each split with its last example before shuffling.
        ids = np.arange(n)
        pad = (-n) % self.batch_size
        if pad:
            ids = np.concatenate((ids, np.repeat(ids[-1], pad)))
        if shuffle:
            ids = np.random.permutation(ids)
        return [ids[i:i+self.batch_size] for i in range(0, len(ids), self.batch_size)]

    def _forecast(self, x, y, step):
        output = []
        with torch.no_grad():
            for ids in progress_iter(self._indices(len(x)), step, unit='batch', device=self.device):
                bx, _ = self._batch(x, y, ids)
                pred, _ = self.engine.pred(bx)
                pred = pred[:, 0, :, 0]
                if self.scaling:
                    pred = self.scaler.inverse_transform(pred)
                output.append(pred.cpu().numpy())
        return np.concatenate(output, axis=0)[:len(x)]

    def train_valid_phase(self, tsTrain):
        p = self.p
        train = self._data(tsTrain.train, 'train')
        raw_valid = np.asarray(tsTrain.valid)
        if np.shares_memory(np.asarray(tsTrain.train), raw_valid) or np.array_equal(train, raw_valid):
            # Official generator uses a 30% chronological validation holdout.
            split = int(len(train) * 0.7)
            train, valid = train[:split], train[split:]
        else:
            valid = self._data(raw_valid, 'valid', train.shape[1])
        c = train.shape[1]
        self.w = int(p.get('seq_in_len', 5))
        self.batch_size = int(p.get('batch_size', 4))
        epochs = int(p.get('epochs', 20))
        splits = int(p.get('num_split', 3))
        k = int(p.get('subgraph_size', 15))
        components = int(p.get('pca_compo', 10))
        if self.w < 1 or self.batch_size < 1 or epochs < 1 or splits < 1 or k < 1 or k > c:
            raise ValueError('invalid window, batch, epoch, node split, or graph top-k configuration')
        # Every partition, including the final remainder, must support top-k.
        splits = min(splits, c // k)
        if int(p.get('in_dim', 1)) != 1 or int(p.get('seq_out_len', 1)) != 1:
            raise ValueError('CST-GL adapter supports one input feature and one-step forecasts')
        data = np.concatenate((train, valid))
        tx, ty = self._windows(data, self.w, len(train))
        vx, vy = self._windows(data, len(train), len(data))
        if components < 1 or components > min(len(vy), c):
            raise ValueError('PCA components exceed validation forecast count or channels')
        self.scaling = bool(p.get('scaling_required', False))
        self.mean = float(tx.mean()) if self.scaling else 0.0
        self.std = float(tx.std()) if self.scaling else 1.0
        if not np.isfinite(self.std) or self.std <= 0:
            raise ValueError('training input standard deviation must be positive and finite')
        self.scaler = _Scaler(self.mean, self.std)
        np.random.seed(int(p.get('seed', 0)))
        torch.manual_seed(int(p.get('seed', 0)))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(p.get('seed', 0)))
        model = _stgnn.stgnn(p.get('gcn_true', True), p.get('buildA_true', True), int(p.get('gcn_depth', 2)), c, self.device,
            dropout=float(p.get('dropout', .1)), subgraph_size=k, node_dim=int(p.get('node_dim', 256)),
            dilation_exponential=int(p.get('dilation_exponential', 1)), conv_channels=int(p.get('conv_channels', 16)),
            residual_channels=int(p.get('residual_channels', 16)), skip_channels=int(p.get('skip_channels', 32)),
            end_channels=int(p.get('end_channels', 64)), seq_length=self.w, in_dim=1, out_dim=1,
            layers=int(p.get('layers', 2)), propalpha=float(p.get('propalpha', .1)),
            tanhalpha=float(p.get('tanhalpha', 20)), layer_norm_affline=True)
        self.engine = _trainer.Trainer(model, float(p.get('learning_rate', .0003)), float(p.get('weight_decay', .0001)),
            p.get('clip', 10), int(p.get('step_size1', 2500)), 1, self.scaler, self.device, self.scaling)
        best_loss, best = float('inf'), None
        step_size2 = int(p.get('step_size2', 100))
        if step_size2 < 1:
            raise ValueError('step_size2 must be positive')
        for epoch in range(1, epochs + 1):
            for iteration, ids in enumerate(progress_iter(self._indices(len(tx), True), 'train forecaster', unit='batch', device=self.device, epoch=epoch, epochs=epochs)):
                bx, by = self._batch(tx, ty, ids)
                if iteration % step_size2 == 0:
                    perm = np.random.permutation(c)
                size = c // splits
                for j in range(splits):
                    nodes = torch.as_tensor(perm[j*size:(j+1)*size if j < splits-1 else c], device=self.device)
                    self.engine.train(bx[:, :, nodes, :], by[:, nodes, :], nodes)
            losses = []
            with torch.no_grad():
                for ids in progress_iter(self._indices(len(vx)), 'validate forecaster', unit='batch', device=self.device, epoch=epoch, epochs=epochs):
                    bx, by = self._batch(vx, vy, ids)
                    losses.append(self.engine.eval(bx, by)[0])
            loss = float(np.mean(losses))
            if np.isfinite(loss) and loss < best_loss:
                best_loss, best = loss, copy.deepcopy(self.engine.model.state_dict())
        if best is None:
            raise ValueError('forecaster produced no finite validation loss')
        self.engine.model.load_state_dict(best)
        train_error = np.abs(ty - self._forecast(tx, ty, 'forecast training'))
        valid_error = np.abs(vy - self._forecast(vx, vy, 'forecast validation'))
        self.history_error = np.concatenate((train_error, valid_error))
        median = np.median(valid_error, axis=0)
        q = np.quantile(valid_error, [.25, .75], axis=0)
        normalized = (valid_error - median) / (q[1] - q[0] + .01)
        self.pca = PCA(n_components=components, svd_solver='full')
        report_progress('fit validation PCA', device=self.device)
        self.pca.fit(normalized)
        report_progress('validation PCA fitted', device=self.device)
        self.history = data
        self.channels = c

    def test_phase(self, tsData):
        test = self._data(tsData.test, 'test', self.channels)
        all_data = np.concatenate((self.history[-self.w:], test))
        x, y = self._windows(all_data, self.w, len(all_data))
        error = np.abs(y - self._forecast(x, y, 'forecast test'))
        all_errors = np.concatenate((self.history_error, error))
        raw_window = self.p.get('normalization_window', 'train_plus_validation')
        window = len(self.history_error) if raw_window is None or raw_window == 'train_plus_validation' else int(raw_window)
        batch = int(self.p.get('error_batch_size', 128))
        if window < 1 or window > len(self.history_error) or batch < 1:
            raise ValueError('invalid error normalization window or batch size')
        results = []
        starts = range(0, len(test), batch)
        for start in progress_iter(starts, 'normalize and score test errors', unit='batch', total=len(starts), device=self.device):
            end = min(start + batch, len(test))
            base = len(self.history_error) + start
            segment = all_errors[base-window:len(self.history_error)+end]
            indices = np.arange(window)[None, :] + np.arange(end-start)[:, None]
            hist = segment[indices]
            med = np.median(hist, axis=1)
            q = np.quantile(hist, [.25, .75], axis=1)
            norm = (error[start:end] - med) / (q[1] - q[0] + .01)
            reconstructed = self.pca.inverse_transform(self.pca.transform(norm))
            results.append(np.abs(reconstructed - norm).sum(axis=1))
        self.score = np.concatenate(results)
        if not np.isfinite(self.score).all():
            raise ValueError('CST-GL produced nonfinite anomaly scores')

    def anomaly_score(self):
        return self.score
