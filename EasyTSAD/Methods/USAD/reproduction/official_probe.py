"""Dynamic audit bridge for the retained official USAD implementation."""

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset


class _Windows(Dataset):
    def __init__(self, values, window):
        self.values = torch.as_tensor(np.asarray(values, dtype=np.float32))
        self.window = window

    def __len__(self):
        return max(0, len(self.values) - self.window + 1)

    def __getitem__(self, index):
        return (self.values[index:index + self.window].reshape(-1),)


def _matrix(values):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 1:
        result = result[:, None]
    if result.ndim != 2 or result.shape[1] == 0:
        raise ValueError("USAD probe values must have shape [time] or [time, channels]")
    if not np.isfinite(result).all():
        raise ValueError("USAD probe values must be finite")
    return result


def _loader(values, window, batch_size):
    return DataLoader(_Windows(values, window), batch_size=batch_size,
                      shuffle=False, num_workers=0)


def score(module, probe):
    """Train and score deterministic probe data through official USAD calls."""
    train = _matrix(probe.get("train", probe["values"]))
    values = _matrix(probe["values"])
    window = 12
    hidden_size = 100
    batch_size = 7919
    epochs = 100
    alpha = 0.5
    beta = 0.5

    if train.shape[1] != values.shape[1]:
        raise ValueError("USAD probe train and values channel counts must match")
    split = int(len(train) * 0.8)
    train_fit, validation = train[:split], train[split:]
    if min(len(train_fit), len(validation)) < window:
        raise ValueError("USAD probe requires at least window_size observations in each training split")

    scaler = MinMaxScaler().fit(train_fit)
    train_loader = _loader(scaler.transform(train_fit), window, batch_size)
    validation_loader = _loader(scaler.transform(validation), window, batch_size)
    device = module.get_default_device()
    model = module.UsadModel(window * train.shape[1], window * hidden_size).to(device)

    def optimizer(parameters):
        return torch.optim.Adam(parameters)

    module.training(epochs, model, train_loader, validation_loader, opt_func=optimizer)
    length = len(values)
    if length == 0:
        return np.empty(0, dtype=np.float64)
    test = scaler.transform(values)
    if length < window:
        test = np.pad(test, ((window - length, 0), (0, 0)), mode="edge")
    test_loader = _loader(test, window, batch_size)
    model.eval()
    parts = module.testing(model, test_loader, alpha=alpha, beta=beta)
    window_scores = torch.cat(parts).detach().cpu().numpy()
    if not np.isfinite(window_scores).all():
        raise ValueError("official USAD produced nonfinite scores")
    if length < window:
        return np.full(length, window_scores[0])
    return np.concatenate((np.full(window - 1, window_scores[0]), window_scores))
