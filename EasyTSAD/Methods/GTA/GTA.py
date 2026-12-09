"""EasyTSAD adapter for the official GTA forecasting model."""
import copy
import importlib
import sys
import threading

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


_IMPORT_LOCK = threading.Lock()


def _upstream_model():
    # The upstream project uses absolute ``models`` and ``utils`` imports.
    # Keep those names scoped to import so other methods can use their own.
    root = __package__ + '.upstream'
    with _IMPORT_LOCK:
        saved = {k: v for k, v in sys.modules.items()
                 if k in ('models', 'utils') or k.startswith(('models.', 'utils.'))}
        for key in saved:
            del sys.modules[key]
        try:
            sys.modules['models'] = importlib.import_module(root + '.models')
            sys.modules['utils'] = importlib.import_module(root + '.utils')
            module = importlib.import_module(root + '.models.gta')
        finally:
            for key in list(sys.modules):
                if key in ('models', 'utils') or key.startswith(('models.', 'utils.')):
                    del sys.modules[key]
            sys.modules.update(saved)
    # Upstream defines one shared graph convolution but references a nonexistent
    # gc_modules[0] at the first level. Use the same shared module at every level.
    def graph_forward(self, x):
        x = x.permute(0, 2, 1)
        for temporal in self.tc_modules:
            x = temporal(x)
            x = self.gc_module(x.transpose(0, 1), self.edge_index).transpose(0, 1)
        return x.transpose(1, 2)
    module.GraphTemporalEmbedding.forward = graph_forward
    return module.GTA


def _array(values, features=None):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError('GTA requires a time-by-channel numeric array')
    if features is not None and x.shape[1] != features:
        raise ValueError('GTA training and test channel counts differ')
    return x


class _Windows(Dataset):
    def __init__(self, values, seq, label, pred):
        self.values = torch.as_tensor(values, dtype=torch.float64)
        self.seq, self.label, self.pred = seq, label, pred

    def __len__(self):
        return max(0, len(self.values) - self.seq - self.pred + 1)

    def __getitem__(self, i):
        end = i + self.seq
        return self.values[i:end], self.values[end-self.label:end+self.pred]


class GTA(BaseMethod):
    def __init__(self, params):
        self.p = dict(seq_len=60, label_len=30, pred_len=24, num_levels=3,
                      d_model=128, n_heads=8, e_layers=3, d_layers=2, d_ff=128,
                      factor=5, dropout=0.05, attn='prob', embed='fixed',
                      activation='gelu', train_epochs=6, batch_size=32,
                      patience=3, learning_rate=0.0001, device='auto')
        self.p.update(params)
        device = self.p['device']
        self.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                                   if device == 'auto' else device)
        self.model = None
        self.score = None

    def _transform(self, values):
        values = np.where(np.isfinite(values), values, self.fill)
        return (values - self.minimum) / self.scale

    def train_valid_phase(self, tsTrain):
        p = self.p
        seq, label, pred = (int(p[k]) for k in ('seq_len', 'label_len', 'pred_len'))
        if seq < 1 or label < 1 or label > seq or pred < 1:
            raise ValueError('GTA requires 0 < label_len <= seq_len and pred_len > 0')
        raw = _array(tsTrain.train)
        if len(raw) == 0:
            raise ValueError('GTA requires nonempty training data')
        self.features = raw.shape[1]
        report_progress('fit training normalization', device=self.device)
        finite = np.isfinite(raw)
        counts = finite.sum(axis=0)
        self.fill = np.divide(np.where(finite, raw, 0).sum(axis=0), counts,
                              out=np.zeros(self.features), where=counts > 0)
        clean = np.where(finite, raw, self.fill)
        self.minimum = clean.min(axis=0)
        self.scale = clean.max(axis=0) - self.minimum
        self.scale[self.scale == 0] = 1
        values = self._transform(raw)
        self.history = values[-seq:].copy()
        report_progress('training normalization fitted', device=self.device)
        windows = _Windows(values, seq, label, pred)
        n = len(windows)
        if n < 2:
            raise ValueError('GTA requires at least two complete training forecast windows')
        # Hold out the last quarter of training windows for checkpoint selection.
        n_valid = max(1, n // 4)
        train_set = Subset(windows, range(n - n_valid))
        valid_set = Subset(windows, range(n - n_valid, n))
        batch = int(p['batch_size'])
        train_loader = DataLoader(train_set, batch_size=batch, shuffle=True,
                                  drop_last=len(train_set) >= batch)
        valid_loader = DataLoader(valid_set, batch_size=batch, shuffle=True,
                                  drop_last=len(valid_set) >= batch)
        cls = _upstream_model()
        self.model = cls(self.features, seq, label, pred, int(p['num_levels']),
                         int(p['factor']), int(p['d_model']), int(p['n_heads']),
                         int(p['e_layers']), int(p['d_layers']), int(p['d_ff']),
                         float(p['dropout']), p['attn'], p['embed'], 'SMAP',
                         p['activation'], self.device).double().to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(p['learning_rate']))
        criterion = torch.nn.MSELoss()
        best, best_state, stale = float('inf'), None, 0
        epochs = int(p['train_epochs'])
        for epoch in range(1, epochs + 1):
            self.model.train()
            for x, y in progress_iter(train_loader, 'training', unit='batch', total=len(train_loader),
                                      device=self.device, epoch=epoch, epochs=epochs):
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                output = self.model(x, y, None, None)
                loss = criterion(output, y[:, -pred:]) + self.model.gt_embedding.gc_module.logits[:, 0].abs().sum()
                loss.backward()
                optimizer.step()
            self.model.eval()
            losses = []
            with torch.no_grad():
                for x, y in progress_iter(valid_loader, 'validation', unit='batch', total=len(valid_loader),
                                          device=self.device, epoch=epoch, epochs=epochs):
                    x, y = x.to(self.device), y.to(self.device)
                    losses.append(criterion(self.model(x, y, None, None), y[:, -pred:]).item())
            val = float(np.mean(losses))
            if np.isfinite(val) and val <= best:
                best, stale = val, 0
                best_state = copy.deepcopy(self.model.state_dict())
            else:
                stale += 1
                if stale >= int(p['patience']):
                    break
            for group in optimizer.param_groups:
                group['lr'] = float(p['learning_rate']) * (0.5 ** (epoch - 1))
        if best_state is None:
            raise RuntimeError('GTA validation produced no finite checkpoint')
        self.model.load_state_dict(best_state)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('Train GTA before scoring')
        p = self.p
        seq, label, pred = (int(p[k]) for k in ('seq_len', 'label_len', 'pred_len'))
        raw = _array(tsData.test, self.features)
        report_progress('transform test data', device=self.device)
        values = self._transform(raw)
        report_progress('test data transformed', device=self.device)
        n = len(values)
        self.score = np.zeros(n, dtype=np.float64)
        if not n:
            return
        history = self.history
        if len(history) < seq:
            history = np.concatenate((np.repeat(history[:1], seq-len(history), axis=0), history))
        joined = np.concatenate((history, values))
        counts = np.zeros(n, dtype=np.int64)
        batch = int(p['batch_size'])
        starts = range(0, n, batch)
        self.model.eval()
        with torch.no_grad():
            for start in progress_iter(starts, 'test forecasting', unit='batch', total=len(starts), device=self.device):
                end = min(start + batch, n)
                x = torch.as_tensor(np.stack([joined[i:i+seq] for i in range(start, end)]),
                                    dtype=torch.float64, device=self.device)
                y = torch.cat((x[:, -label:], torch.zeros((end-start, pred, self.features),
                                                           dtype=torch.float64, device=self.device)), dim=1)
                forecasts = self.model(x, y, None, None).cpu().numpy()
                for i, forecast in enumerate(forecasts, start):
                    length = min(pred, n-i)
                    errors = ((forecast[:length] - values[i:i+length]) ** 2).sum(axis=1)
                    self.score[i:i+length] += errors
                    counts[i:i+length] += 1
        self.score /= counts

    def anomaly_score(self):
        return self.score
