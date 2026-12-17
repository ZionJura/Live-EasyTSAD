"""Bridge the bound upstream MTGFLOW model to the audit's array interface.

The training protocol and pointwise projection follow the EasyTSAD adapter;
the model and likelihood computation remain in the bound upstream module.
"""
import random

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


class _Windows(Dataset):
    def __init__(self, values, window, stride, include_last):
        self.values = torch.from_numpy(np.asarray(values, dtype=np.float32))
        self.window = window
        self.starts = range(0, len(values) - window + int(include_last), stride)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        return self.values[start:start + self.window].T.unsqueeze(-1)


def _matrix(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError('MTGFLOW requires finite [time] or [time, channels] data')
    return values


def score(module, probe):
    train = _matrix(probe.get('train', probe['values']))
    values = _matrix(probe['values'])
    window, stride, batch_size, epochs = 60, 10, 512, 40
    if len(train) <= window or len(values) < window:
        raise ValueError('MTGFLOW requires training length > 60 and scoring length >= 60')
    if train.shape[1] != values.shape[1]:
        raise ValueError('MTGFLOW training and scoring channel counts must match')

    random.seed(15)
    np.random.seed(15)
    torch.manual_seed(15)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(15)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    scaler = StandardScaler().fit(train)
    training = _Windows(scaler.transform(train), window, stride, False)
    loader = DataLoader(training, batch_size=batch_size, shuffle=True)
    model = module.MTGFLOW(1, 1, 32, 1, window, train.shape[1],
                           dropout=0.0, model='MAF', batch_norm=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=0.0005)
    for _ in range(epochs):
        model.train()
        for batch in loader:
            optimizer.zero_grad()
            loss = -model(batch.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
            optimizer.step()

    scoring = _Windows(scaler.transform(values), window, 1, True)
    loader = DataLoader(scoring, batch_size=batch_size, shuffle=False)
    model.eval()
    with torch.no_grad():
        parts = [-model.test(batch.to(device)).cpu().numpy() for batch in loader]
    scores = np.concatenate(parts)
    return np.concatenate((np.full(window - 1, scores[0]), scores))
