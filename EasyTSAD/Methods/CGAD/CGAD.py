"""EasyTSAD interface for the official CGAD forecaster and causal graph."""
import copy
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import minmax_scale
from torch.utils.data import Dataset, DataLoader, Subset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _load_upstream(filename, package, replacements):
    path = Path(__file__).parent / 'upstream' / 'src' / filename
    source = path.read_text(encoding='utf-8')
    for old, new in replacements:
        source = source.replace(old, new)
    namespace = {'__name__': package + '._adapter_module', '__package__': package, '__file__': str(path)}
    exec(compile(source, str(path), 'exec'), namespace)
    return namespace


def _network():
    return _load_upstream('mtgnn.py', __package__ + '.upstream.src', [
        ('from src.layers import dilated_inception, GCN, LayerNorm',
         'from .layers import dilated_inception, GCN, LayerNorm')])['gtnet']


def _transfer_entropy():
    return _load_upstream('te/te_compute.py', __package__ + '.upstream.src.te', [
        ('import src.te.helper as helper', 'from . import helper'),
        ('import src.te.GPU_TE as gte', 'from . import GPU_TE as gte'),
        ('import src.te.CPU_TE as cte', 'from . import CPU_TE as cte')])['te_compute']


def _series(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError('CGAD requires finite time-by-channel numeric data')
    return x


class _Windows(Dataset):
    def __init__(self, data, window):
        self.data = torch.as_tensor(np.asarray(data, dtype=np.float32))
        self.window = window

    def __len__(self):
        return max(0, len(self.data) - self.window)

    def __getitem__(self, index):
        t = index + self.window
        return self.data[index:t].T, self.data[t]


class CGAD(BaseMethod):
    def __init__(self, params):
        self.params = params
        self.window = int(params.get('seq_in_len', 15))
        self.batch_size = int(params.get('batch_size', 32))
        self.epochs = int(params.get('epochs', 10))
        self.val_fraction = float(params.get('validation_fraction', 0.2))
        if min(self.window, self.batch_size, self.epochs) < 1 or not 0 < self.val_fraction < 1:
            raise ValueError('CGAD requires positive window, batch size and epochs, and a validation fraction between 0 and 1')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scores = None

    def _graph(self, data):
        n, channels = data.shape
        if channels == 1:
            return torch.empty((2, 0), dtype=torch.long), torch.empty(0)
        length = min(n, int(self.params.get('te_max_processing_length', 2000)))
        count = min(n // length, int(self.params.get('te_max_sampling', 15)))
        k = int(self.params.get('te_knn', 3))
        embedding = int(self.params.get('te_embedding', 1))
        if count < 1 or length <= k + embedding:
            raise ValueError('CGAD training data is too short for transfer entropy estimation')
        te = _transfer_entropy()
        matrices = np.zeros((count, channels, channels), dtype=np.float64)
        starts = [random.randint(0, max(0, n - length - 1)) for _ in range(count)]
        pairs = ((s, i, j) for s in range(count) for i in range(channels) for j in range(channels) if i != j)
        total = count * channels * (channels - 1)
        for sample, i, j in progress_iter(pairs, 'transfer_entropy', unit='pair', total=total, device='cpu'):
            section = data[starts[sample]:starts[sample] + length]
            matrices[sample, i, j] = te(section[:, i], section[:, j], k=k, embedding=embedding, safetyCheck=False, GPU=False)
        adjacency = matrices.mean(axis=0)
        if not np.isfinite(adjacency).all():
            raise ValueError('CGAD transfer entropy produced non-finite values')
        adjacency[adjacency <= float(self.params.get('te_min_weak_relation', 0.1))] = 0
        edge_index = torch.from_numpy(np.stack(np.nonzero(adjacency))).long()
        weights = torch.from_numpy(adjacency[tuple(edge_index.numpy())])
        if len(weights) > 1:
            lo, hi = weights.min(), weights.max()
            weights = (weights - lo) / (hi - lo + 0.00001) if lo != hi else weights / hi
        return edge_index, weights

    def _loader(self, dataset):
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

    def train_valid_phase(self, tsTrain):
        self.model = None
        self.scores = None
        raw_train = np.asarray(tsTrain.train)
        train = _series(raw_train)
        self.channels = train.shape[1]
        valid_raw = getattr(tsTrain, 'valid', None)
        distinct = valid_raw is not None and not np.shares_memory(raw_train, np.asarray(valid_raw)) and not np.array_equal(raw_train, np.asarray(valid_raw))
        if distinct:
            valid = _series(valid_raw)
            if valid.shape[1] != self.channels:
                raise ValueError('CGAD validation channel count differs from training')
            train_windows = _Windows(train, self.window)
            combined = _Windows(np.concatenate((train, valid)), self.window)
            valid_windows = Subset(combined, range(max(0, len(train) - self.window), len(combined)))
            graph_data = train
        else:
            all_windows = _Windows(train, self.window)
            split = int((1.0 - self.val_fraction) * len(all_windows))
            train_windows = Subset(all_windows, range(split))
            valid_windows = Subset(all_windows, range(split, len(all_windows)))
            graph_data = train[:self.window + split]
        if len(train_windows) == 0 or len(valid_windows) == 0:
            raise ValueError('CGAD needs at least one training and validation forecast window')
        seed = int(self.params.get('seed', 0))
        np.random.seed(seed)
        torch.manual_seed(seed)
        report_progress('build_causal_graph', device='cpu')
        edges, weights = self._graph(graph_data)
        report_progress('build_causal_graph_complete', device='cpu')
        self.model = _network()(self.device, self.channels, edges, weights, self.window, bool(len(weights))).to(self.device)
        train_loader, valid_loader = self._loader(train_windows), self._loader(valid_windows)
        best, best_state = float('inf'), None
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.params.get('learning_rate', 0.001)), weight_decay=float(self.params.get('weight_decay', 0.0)))
            for x, y in progress_iter(train_loader, 'fit', unit='batch', total=len(train_loader), device=self.device, epoch=epoch, epochs=self.epochs):
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                prediction = self.model(x.unsqueeze(1)).reshape(len(x), self.channels)
                loss = torch.nn.functional.mse_loss(prediction, y, reduction='sum')
                if not torch.isfinite(loss):
                    raise ValueError('CGAD training produced non-finite loss')
                loss.backward()
                optimizer.step()
            self.model.eval()
            total_loss = 0.0
            with torch.no_grad():
                for x, y in progress_iter(valid_loader, 'validate', unit='batch', total=len(valid_loader), device=self.device, epoch=epoch, epochs=self.epochs):
                    x, y = x.to(self.device), y.to(self.device)
                    prediction = self.model(x.unsqueeze(1)).reshape(len(x), self.channels)
                    loss = torch.nn.functional.mse_loss(prediction, y, reduction='sum')
                    if not torch.isfinite(loss):
                        raise ValueError('CGAD validation produced non-finite loss')
                    total_loss += loss.item()
            if (epoch > 1 or self.epochs == 1) and total_loss < best:
                best = total_loss
                best_state = copy.deepcopy(self.model.state_dict())
        if best_state is None:
            raise ValueError('CGAD could not select a finite validation checkpoint')
        self.model.load_state_dict(best_state)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('CGAD must be trained before scoring')
        self.scores = None
        test = _series(tsData.test)
        if test.shape[1] != self.channels:
            raise ValueError('CGAD test channel count differs from training')
        if len(test) <= self.window:
            raise ValueError('CGAD test series must be longer than seq_in_len')
        loader = self._loader(_Windows(test, self.window))
        self.model.eval()
        errors = []
        with torch.no_grad():
            for x, y in progress_iter(loader, 'score_forecasts', unit='batch', total=len(loader), device=self.device):
                prediction = self.model(x.to(self.device).unsqueeze(1)).reshape(len(x), self.channels).cpu().numpy()
                if not np.isfinite(prediction).all():
                    raise ValueError('CGAD forecast contains non-finite values')
                errors.append(np.square(prediction.astype(np.float64) - y.numpy().astype(np.float64)))
        error = np.concatenate(errors, axis=0)
        if not np.isfinite(error).all():
            raise ValueError('CGAD forecast errors are non-finite')
        report_progress('normalize_anomaly_scores', device='cpu')
        scaled = minmax_scale(error, axis=0)
        median = np.median(scaled, axis=0)
        mad = np.median(np.abs(scaled - median), axis=0)
        score = np.max((scaled - median) / (mad + float(self.params.get('mad_epsilon', 1e-5))), axis=1)
        score = (score - score.min()) / (score.max() - score.min() + float(self.params.get('score_minmax_epsilon', 1e-8)))
        if not np.isfinite(score).all():
            raise ValueError('CGAD anomaly scores are non-finite')
        self.scores = np.concatenate((np.full(self.window, score[0]), score))
        report_progress('normalize_anomaly_scores_complete', device='cpu')

    def anomaly_score(self):
        if self.scores is None:
            raise RuntimeError('CGAD must be scored before retrieving anomaly scores')
        return self.scores
