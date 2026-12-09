"""EasyTSAD interface for the official FuSAGNet implementation."""
import copy
import importlib
import random
import sys
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import iqr
from torch.utils.data import DataLoader, RandomSampler, BatchSampler

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.datasets.TimeDataset import TimeDataset

# The upstream model uses an absolute `util.time` import although it is vendored.
# Resolve it locally during import without retaining a global top-level alias.
_util = importlib.import_module('.upstream.util', __package__)
_previous_util = sys.modules.get('util')
_previous_time = sys.modules.get('util.time')
try:
    sys.modules['util'] = _util
    sys.modules.pop('util.time', None)
    from .upstream.models.FuSAGNet import FuSAGNet as UpstreamModel
finally:
    if _previous_util is None:
        sys.modules.pop('util', None)
    else:
        sys.modules['util'] = _previous_util
    if _previous_time is None:
        sys.modules.pop('util.time', None)
    else:
        sys.modules['util.time'] = _previous_time


class _TrainingBatches(BatchSampler):
    """Keep the last singleton with the preceding batch for batch normalization."""
    def __iter__(self):
        batches = super().__iter__()
        previous = None
        for batch in batches:
            if previous is not None:
                if len(batch) == 1:
                    previous.extend(batch)
                    yield previous
                    return
                yield previous
            previous = batch
        if previous is not None:
            yield previous

    def __len__(self):
        n = len(self.sampler)
        return (n + self.batch_size - 1) // self.batch_size - int(n > self.batch_size and n % self.batch_size == 1)


def _kl(p, q):
    p, q = F.softmax(p, dim=1), F.softmax(q, dim=1)
    return torch.sum(p * torch.log(p / q)) + torch.sum((1 - p) * torch.log((1 - p) / (1 - q)))


def _array(data, name):
    value = np.asarray(data, dtype=np.float64)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError(f'{name} must be a finite [time, channels] array')
    return value


def _raw(data):
    return np.concatenate((data.T, np.zeros((1, len(data)))), axis=0).tolist()


def _scores(pred, target):
    # The upstream median and IQR use all residuals, including window positions.
    result = []
    for channel in range(pred.shape[1]):
        delta = pred[:, channel] - target[:, channel]
        median, spread = np.median(delta), iqr(delta, axis=None)
        if delta.ndim > 1:
            delta = delta.max(axis=1)
        error = np.abs((delta - median) / (abs(spread) + 0.01))
        smooth = np.zeros_like(error)
        for i in range(3, len(error)):
            smooth[i] = np.mean(error[i - 3:i + 1])
        result.append(smooth)
    return np.asarray(result)


class FuSAGNet(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        defaults = dict(batch=32, epoch=50, slide_win=5, slide_stride=1, dim=64,
                        out_layer_num=1, out_layer_inter_dim=64, decay=0.0,
                        val_ratio=0.2, topk=15, lr=0.001, random_seed=-999,
                        alpha=0.5, beta=1.0)
        defaults.update(self.params)
        self.p = defaults
        self.model = None
        self.score = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _dataset(self, data, mode, extrema=None):
        kwargs = {} if extrema is None else dict(min_train=extrema[0], max_train=extrema[1])
        return TimeDataset(_raw(data), self.edge, mode=mode, task='forecasting',
                           config={'slide_win': self.p['slide_win'], 'slide_stride': self.p['slide_stride']}, **kwargs)

    def _loss(self, outputs, x, y):
        forecast, recon = outputs[:2]
        return (self.p['alpha'] * torch.sqrt(F.mse_loss(forecast, y)) +
                (1 - self.p['alpha']) * (F.mse_loss(recon, x) + self.p['beta'] * _kl(outputs[-2], outputs[-1])))

    def _evaluate(self, loader, step, epoch=None, collect=False):
        self.model.eval()
        losses, forecasts, targets, recons, windows = [], [], [], [], []
        with torch.no_grad():
            for x, y, _, edge in progress_iter(loader, step, unit='batch', total=len(loader), device=self.device,
                                                epoch=epoch, epochs=self.p['epoch'] if epoch is not None else None):
                x, y, edge = (v.float().to(self.device) for v in (x, y, edge))
                outputs = self.model(x, y, edge)
                losses.append(self._loss(outputs, x, y).item())
                if collect:
                    forecasts.append(outputs[0].cpu().numpy())
                    targets.append(y.cpu().numpy())
                    recons.append(outputs[1].cpu().numpy())
                    windows.append(x.cpu().numpy())
        if collect:
            return tuple(np.concatenate(v, axis=0) for v in (forecasts, targets, recons, windows))
        return float(np.mean(losses))

    def train_valid_phase(self, tsTrain):
        p = self.p
        data = _array(tsTrain.train, 'train')
        n, channels = data.shape
        groups = p.get('process_dict')
        if not isinstance(groups, dict) or not groups or any(not isinstance(v, int) or v < 2 for v in groups.values()) or sum(groups.values()) != channels:
            raise ValueError('FuSAGNet requires ordered process_dict group sizes >= 2 that sum to the channel count; verify sensor order')
        if not 1 <= p['topk'] <= channels:
            raise ValueError('topk must be between 1 and the number of channels')
        if p['batch'] < 2 or p['epoch'] < 1 or p['slide_win'] < 1 or p['slide_stride'] < 1 or not 0 < p['val_ratio'] < 1:
            raise ValueError('Invalid batch, epoch, window, stride or validation ratio')
        seed = p['random_seed'] if p['random_seed'] >= 0 else random.randint(0, 100)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        # Split rows before scaling, so held-out validation does not fit extrema.
        split = int(n * (1 - p['val_ratio']))
        fit, valid = data[:split], data[split:]
        w = p['slide_win']
        if len(fit) <= w or len(valid) <= w:
            raise ValueError('Both fitting and held-out validation portions need more rows than slide_win')
        self.channels = channels
        self.edge = torch.tensor([(i, j) for i in range(channels) for j in range(channels) if i != j], dtype=torch.long).T.contiguous()
        report_progress('prepare fitting windows', device=self.device)
        train_data = self._dataset(fit, 'train')
        self.extrema = train_data.get_train_min_max()
        valid_data = self._dataset(valid, 'test', self.extrema)
        if len(train_data) < 2:
            raise ValueError('FuSAGNet needs at least two training windows for batch normalization')
        train_loader = DataLoader(train_data, batch_sampler=_TrainingBatches(RandomSampler(train_data), p['batch'], False))
        valid_loader = DataLoader(valid_data, batch_size=p['batch'], shuffle=False)
        self.model = UpstreamModel([self.edge], channels, dim=p['dim'], window_size=w,
                                   out_layer_num=p['out_layer_num'], out_layer_inter_dim=p['out_layer_inter_dim'],
                                   topk=p['topk'], process_dict=groups).to(self.device)
        # Upstream GraphLayer.forward indexes x as a pair before testing its type.
        # Supplying the equivalent (source, target) pair works with modern PyG.
        for layer in self.model.gnn_layers:
            graph = layer.gnn
            original = graph.forward
            def pair_forward(_self, x, edge_index, embedding, return_attention_weights=False, _original=original):
                return _original((x, x) if torch.is_tensor(x) else x, edge_index, embedding, return_attention_weights)
            graph.forward = MethodType(pair_forward, graph)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=p['lr'], weight_decay=p['decay'])
        best, best_state, stale = float('inf'), None, 0
        for epoch in range(1, p['epoch'] + 1):
            self.model.train()
            for x, y, _, edge in progress_iter(train_loader, 'training', unit='batch', total=len(train_loader),
                                                device=self.device, epoch=epoch, epochs=p['epoch']):
                x = x + torch.randn(x.size())
                x, y, edge = (v.float().to(self.device) for v in (x, y, edge))
                optimizer.zero_grad()
                loss = self._loss(self.model(x, y, edge), x, y)
                loss.backward()
                optimizer.step()
            val_loss = self._evaluate(valid_loader, 'validation', epoch=epoch)
            if val_loss < best:
                best, best_state, stale = val_loss, copy.deepcopy(self.model.state_dict()), 0
            else:
                stale += 1
            if stale >= p['epoch'] // 5:
                break
        if best_state is None:
            raise ValueError('FuSAGNet validation produced no finite checkpoint')
        self.model.load_state_dict(best_state)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('FuSAGNet must be fitted before scoring')
        data = _array(tsData.test, 'test')
        if data.shape[1] != self.channels:
            raise ValueError('Test channel count must match training')
        w = self.p['slide_win']
        if len(data) <= w:
            raise ValueError('Test series must contain more rows than slide_win')
        report_progress('prepare test windows', device=self.device)
        loader = DataLoader(self._dataset(data, 'test', self.extrema), batch_size=self.p['batch'], shuffle=False)
        forecast, target, recon, windows = self._evaluate(loader, 'test inference', collect=True)
        report_progress('normalize and combine scores', device=self.device)
        f, r = _scores(forecast, target), _scores(recon, windows)
        alpha = self.p['alpha']
        combined = f * r / (alpha * r + (1 - alpha) * f + 0.01)
        self.score = np.concatenate((np.zeros(w), combined.max(axis=0)))
        if not np.isfinite(self.score).all():
            raise ValueError('FuSAGNet produced non-finite anomaly scores')

    def anomaly_score(self):
        return self.score
