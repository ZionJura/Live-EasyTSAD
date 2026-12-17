"""Adapt deterministic audit arrays to the retained official RTNet implementation.

The official experiment expects dataset files and GPU-specific setup.  This bridge
supplies in-memory windows and timeline alignment for the default RTNet config.
"""
from copy import deepcopy
from pathlib import Path
import sys
import tomllib

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


class _Windows(Dataset):
    def __init__(self, values, window):
        self.values = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
        self.window = window

    def __len__(self):
        return max(0, len(self.values) - self.window + 1)

    def __getitem__(self, index):
        return self.values[index:index + self.window]


def _array(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError('expected [time] or [time, channels]')
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def score(module, probe):
    # Resolve imports from the source tree containing the controller-bound module.
    source = Path(module.__file__).resolve()
    upstream = next(p for p in source.parents if p.name == 'upstream')
    sys.path.insert(0, str(upstream))
    from models.RT.model import RF
    from utils.tools import loss_process, adjust_learning_rate, anomaly_adjustment
    from types import SimpleNamespace

    config = Path(__file__).resolve().parent.parent / 'config.toml'
    with config.open('rb') as f:
        p = tomllib.load(f)['Model_Params']['Default']
    train = _array(probe.get('train', probe['values']))
    values = _array(probe['values'])
    if len(train) < 2 or values.shape[1] != train.shape[1]:
        raise ValueError('probe requires training data and matching channel counts')
    if not len(values):
        return []
    split = int(len(train) * 0.8)
    train, valid = train[:split], train[split:]
    window = int(p['input_len'])
    channels = train.shape[1]
    if not p['LIN']:
        scaler = StandardScaler().fit(train)
        train, valid, values = (scaler.transform(x) for x in (train, valid, values))

    def loader(data, shuffle, drop_last):
        if len(data) < window:
            data = np.concatenate((np.repeat(data[:1], window - len(data), axis=0), data))
        dataset = _Windows(data, window)
        return DataLoader(dataset, batch_size=int(p['batch_size']), shuffle=shuffle,
                          drop_last=drop_last and len(dataset) >= int(p['batch_size']))

    train_loader = loader(train, True, True)
    valid_loader = loader(valid, True, True)
    model = RF(channels, channels, window, int(p['kernel']), int(p['block_nums']),
               int(p['d_model']), int(p['pyramid']), bool(p['LIN']), float(p['dropout'])).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(p['learning_rate']))
    criterion = torch.nn.MSELoss()
    schedule = SimpleNamespace(lradj=p['lradj'], learning_rate=float(p['learning_rate']))
    best, state, stale = float('inf'), None, 0
    for epoch in range(int(p['train_epochs'])):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            pred, target = model(batch)
            loss_process(pred, target, criterion, flag=0).backward()
            optimizer.step()
        model.eval()
        losses = []
        with torch.no_grad():
            for batch in valid_loader:
                pred, target = model(batch)
                losses.append(float(loss_process(pred, target, criterion, flag=1)))
        loss = float(np.mean(losses))
        if loss <= best:
            best, state, stale = loss, deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= int(p['patience']):
                break
        adjust_learning_rate(optimizer, epoch + 1, schedule)
    if state is None:
        raise ValueError('official RTNet validation produced no finite loss')
    model.load_state_dict(state)
    model.eval()
    padded = np.concatenate((np.repeat(values[:1], window - 1, axis=0), values))
    errors, masked = [], [[] for _ in range(int(p['drop']))]
    with torch.no_grad():
        for batch in loader(padded, False, False):
            pred, target = model(batch.clone())
            errors.append(((pred - target) ** 2).numpy().reshape(-1, channels))
            for i in range(len(masked)):
                pred_drop, _ = model(batch.clone(), i + 1)
                masked[i].append(((pred_drop - target) ** 2).numpy().reshape(-1, channels))
    mse = np.nan_to_num(np.concatenate(errors), nan=0.0, posinf=0.0, neginf=0.0)
    if masked:
        initial = mse.mean(axis=1)
        threshold = np.percentile(initial, 100 - float(p['anomaly_ratio']))
        masks = {i: np.nan_to_num(np.concatenate(parts), nan=0.0, posinf=0.0, neginf=0.0)
                 for i, parts in enumerate(masked)}
        with np.errstate(divide='ignore', invalid='ignore'):
            mse, _ = anomaly_adjustment((initial > threshold).astype(int), masks, mse,
                                        channels, float(p['thresh']), len(masked))
    return np.nan_to_num(mse.mean(axis=1), nan=0.0, posinf=0.0, neginf=0.0)
