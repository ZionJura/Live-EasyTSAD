"""In-memory probe adapter for the retained official GTA experiment."""
from pathlib import Path
import importlib
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class _Windows(Dataset):
    def __init__(self, values, seq, label, pred, scored=False):
        self.values = np.asarray(values, dtype=np.float64)
        self.seq, self.label, self.pred, self.scored = seq, label, pred, scored

    def __len__(self):
        return max(0, len(self.values) - self.seq - self.pred + 1)

    def __getitem__(self, i):
        end = i + self.seq
        x = self.values[i:end]
        y = self.values[end-self.label:end+self.pred]
        # GTA's SMAP/MSL embedding ignores temporal markers.
        xm = np.zeros((self.seq, 6), dtype=np.float64)
        ym = np.zeros((self.label+self.pred, 6), dtype=np.float64)
        item = (x, y, xm, ym)
        return item + (np.zeros(self.pred, dtype=np.int64),) if self.scored else item


def score(module, probe):
    train = np.asarray(probe.get('train', probe['values']), dtype=np.float64)
    values = np.asarray(probe['values'], dtype=np.float64)
    if train.ndim == 1:
        train = train[:, None]
    if values.ndim == 1:
        values = values[:, None]
    if train.ndim != 2 or values.ndim != 2 or not len(train) or not len(values) or train.shape[1] != values.shape[1]:
        raise ValueError('GTA needs nonempty time-by-channel train and values arrays with matching channels')
    if not np.isfinite(train).all() or not np.isfinite(values).all():
        raise ValueError('GTA probe requires finite inputs')

    # The controller binds module to upstream/models/gta.py. Reuse that exact
    # class when loading the official experiment and its absolute imports.
    root = str(Path(module.__file__).resolve().parent.parent)
    sys.path.insert(0, root)
    sys.modules['models.gta'] = module
    exp_module = importlib.import_module('exp.exp_gta_dad')
    # Official forward uses gc_modules[0] once, but constructs only gc_module.
    # Alias the constructed shared convolution without replacing its forward.
    module.GraphTemporalEmbedding.gc_modules = property(lambda self: (self.gc_module,))

    args = SimpleNamespace(model='gta', data='SMAP', num_nodes=train.shape[1],
        seq_len=60, label_len=30, pred_len=24, num_levels=3, factor=5,
        d_model=128, n_heads=8, e_layers=3, d_layers=2, d_ff=128,
        dropout=0.05, attn='prob', embed='fixed', activation='gelu',
        learning_rate=0.0001, train_epochs=6, batch_size=32, patience=3,
        lradj='type1', use_gpu=False, gpu=0)
    minimum = train.min(axis=0)
    scale = train.max(axis=0) - minimum
    scale[scale == 0] = 1
    train = (train - minimum) / scale
    values = (values - minimum) / scale
    windows = _Windows(train, args.seq_len, args.label_len, args.pred_len)
    if len(windows) < 2:
        raise ValueError('GTA needs at least two complete training windows for training and validation')
    split = max(1, int(len(windows) * 0.8))
    split = min(split, len(windows)-1)
    train_set = torch.utils.data.Subset(windows, range(split))
    val_windows = _Windows(train, args.seq_len, args.label_len, args.pred_len, True)
    val_set = torch.utils.data.Subset(val_windows, range(split, len(windows)))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False)

    context = train[-args.seq_len:]
    if len(context) < args.seq_len:
        context = np.concatenate((np.repeat(train[:1], args.seq_len-len(context), axis=0), context))
    padded = np.concatenate((context, values, np.repeat(values[-1:], args.pred_len-1, axis=0)))
    test_set = _Windows(padded, args.seq_len, args.label_len, args.pred_len, True)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, drop_last=False)

    class Experiment(exp_module.Exp_GTA_DAD):
        def _get_data(self, flag):
            if flag == 'train':
                return train_set, train_loader
            if flag == 'val' or self.training_probe:
                return val_set, val_loader
            return test_set, test_loader

    # The official experiment writes checkpoints and forecasts relative to cwd.
    with tempfile.TemporaryDirectory(prefix='gta-official-probe-') as scratch:
        old_cwd = os.getcwd()
        try:
            os.chdir(scratch)
            experiment = Experiment(args)
            experiment.training_probe = True
            experiment.train('probe')
            experiment.training_probe = False
            experiment.test('probe')
            forecasts = np.load('results/probe/pred.npy')
        finally:
            os.chdir(old_cwd)
    scores = np.zeros(len(values), dtype=np.float64)
    counts = np.zeros(len(values), dtype=np.int64)
    for start, forecast in enumerate(forecasts):
        length = min(args.pred_len, len(values)-start)
        scores[start:start+length] += np.square(forecast[:length] - values[start:start+length]).sum(axis=1)
        counts[start:start+length] += 1
    if np.any(counts == 0):
        raise RuntimeError('official GTA forecasts did not cover all probe timestamps')
    return scores / counts
