"""Thin audit bridge for the retained official CGAD implementation.

The model, graph construction, training, loss, and score primitives remain in
``upstream``. This bridge only binds deterministic probe arrays to the
upstream file based graph loader and returns the official continuous scores.
"""
import copy
import random
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

try:
    from EasyTSAD.Runtime.Progress import report_progress
except ImportError:  # The controller may load this bridge outside the package.
    def report_progress(*args, **kwargs):
        return None


def _as_series(value, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[1] == 0 or not np.isfinite(array).all():
        raise ValueError(f'CGAD probe {name} must be finite [time, channels] data')
    return array


def score(module, probe):
    """Run the official CGAD path on deterministic in-memory probe data."""
    raw_train = probe['train'] if 'train' in probe else probe['values']
    train = _as_series(raw_train, 'train')
    values = _as_series(probe['values'], 'values')
    if train.shape[1] != values.shape[1]:
        raise ValueError('CGAD probe train and values must have matching channels')

    window, batch_size, epochs = 15, 32, 10
    if len(train) <= window or len(values) <= window:
        raise ValueError('CGAD probe needs a complete forecast window')

    seed = int(probe.get('seed', 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device('cpu')

    # process_adj.build_causal_graph is the official graph implementation. It
    # reads train.npy and writes edge tensors, so bind only those I/O calls.
    import src.process_adj as graph

    saved = []
    report_progress('official_graph_start', unit='call', completed=0, total=1, device=device)
    with patch.object(graph.np, 'load', return_value=train), \
         patch.object(graph.os, 'makedirs'), \
         patch.object(graph.torch, 'save', side_effect=lambda obj, path: saved.append(obj)):
        graph.build_causal_graph('probe', '')
    report_progress('official_graph_complete', unit='call', completed=1, total=1, device=device)
    if len(saved) != 2:
        raise RuntimeError('official CGAD graph builder did not produce edge tensors')
    edges, weights = saved

    train_set = module.TimeDataset(train.T, window, batch_size, mode='Training')
    test_set = module.TimeDataset(values.T, window, batch_size, mode='Testing')
    split = int(0.8 * len(train_set))
    if split == 0 or split == len(train_set) or len(test_set) == 0:
        raise ValueError('CGAD probe has too few forecast windows')
    fit_loader = DataLoader(Subset(train_set, range(split)), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(Subset(train_set, range(split, len(train_set))), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    model = module.gtnet(device, train.shape[1], edges, weights, window, bool(len(weights))).to(device)
    best, state = float('inf'), None
    report_progress('official_fit_start', unit='call', completed=0, total=epochs, device=device)
    for epoch in range(1, epochs + 1):
        # These are the official training and validation calls; they have no
        # callback API, so their boundaries are reported around the calls.
        report_progress('official_fit_epoch_start', unit='epoch', completed=epoch - 1, total=epochs, device=device, epoch=epoch, epochs=epochs)
        module.train(model, device, fit_loader)
        loss = module.evaluate(model, device, val_loader)
        report_progress('official_fit_epoch_complete', unit='epoch', completed=epoch, total=epochs, device=device, epoch=epoch, epochs=epochs)
        if epoch > 1 and loss < best:
            best, state = loss, copy.deepcopy(model.state_dict())
    report_progress('official_fit_complete', unit='call', completed=epochs, total=epochs, device=device)
    if state is None:
        raise ValueError('CGAD could not select a validation checkpoint')
    model.load_state_dict(state)

    model.eval()
    predictions, targets = [], []
    report_progress('official_score_start', unit='call', completed=0, total=1, device=device)
    # Official test() squeezes singleton node dimensions. Direct official
    # forwards preserve [batch, channels] so the probe also supports UTS.
    with torch.no_grad():
        for x, y in test_loader:
            predictions.append(
                model(x.to(device, dtype=torch.float).unsqueeze(1))
                .reshape(len(x), train.shape[1]).cpu().numpy()
            )
            targets.append(y.numpy())
    predictions, targets = np.concatenate(predictions), np.concatenate(targets)
    errors = np.stack([
        module.get_error(np.stack((predictions[:, i], targets[:, i])))
        for i in range(train.shape[1])
    ])
    scores, _, _ = module.min_max(np.max(errors, axis=0))
    report_progress('official_score_complete', unit='call', completed=1, total=1, device=device)
    # Preserve the explicit adapter boundary convention for timestamps before
    # the first retained official forecast window.
    return np.concatenate((np.full(len(values) - len(scores), scores[0]), scores))
