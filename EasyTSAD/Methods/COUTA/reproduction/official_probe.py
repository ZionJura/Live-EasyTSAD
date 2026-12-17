"""Thin bridge for dynamic comparison with the retained official COUTA code."""
import tempfile

import numpy as np
import pandas as pd
import torch


def score(module, probe):
    """Fit the bound official detector and return aligned raw anomaly scores."""
    train = np.asarray(probe.get('train', probe['values']), dtype=float)
    values = np.asarray(probe['values'], dtype=float)
    if train.ndim == 1:
        train = train[:, None]
    if values.ndim == 1:
        values = values[:, None]
    if (train.ndim != 2 or values.ndim != 2 or train.shape[0] == 0 or
            values.shape[0] == 0 or train.shape[1] == 0 or
            train.shape[1] != values.shape[1]):
        raise ValueError('COUTA requires nonempty time-by-channel arrays with matching channels')

    train = pd.DataFrame(train.copy())
    values = pd.DataFrame(values.copy())
    minimum, maximum = train.min(), train.max()
    for col in train.columns:
        lo, hi = minimum[col], maximum[col]
        if hi != lo:
            train[col] = (train[col] - lo) / (hi - lo)
            values[col] = ((values[col] - lo) / (hi - lo)).clip(-4, 5)
        elif lo != 0:
            train[col] = train[col] / lo
            values[col] = values[col] / lo
    train = train.interpolate().bfill()
    values = values.interpolate().bfill()

    options = dict(
        sequence_length=100, stride=1, num_epochs=40, batch_size=64,
        lr=0.0001, ss_type='FULL', hidden_dims=32, emb_dim=32,
        rep_hidden=32, pretext_hidden=16, kernel_size=2, dropout=0.0,
        bias=True, alpha=0.1, neg_batch_ratio=0.2, es=False,
        train_val_pc=0.25, seed=42, nac=True, umc=True,
        device='cuda' if torch.cuda.is_available() else 'cpu',
    )
    detector = getattr(module, 'COUTA', None) or getattr(module, 'model_class', None)
    if detector is None:
        raise AttributeError('bound official module does not expose the COUTA detector')

    with tempfile.TemporaryDirectory(prefix='couta-probe-') as directory:
        model = detector(model_dir=directory, **options)
        model.fit(train)
        prediction = model.predict(values)
    return np.asarray(prediction['score_t'])
