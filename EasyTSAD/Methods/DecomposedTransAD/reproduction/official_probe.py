"""Deterministic bridge for dynamic comparison with retained upstream source.

The upstream checkout exposes the FREQ_ATT model but no training or scoring
entrypoint. This bridge supplies the adapter policy needed to exercise that
retained model: training-only channel normalization, next-point forecasting,
Adam/MSE fitting, validation on the training split, and point-aligned forecast
scores with neutral padding before the first complete window.
"""

import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from EasyTSAD.Runtime.Progress import progress_iter, report_progress


def _array(value):
    data = np.asarray(value, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[1] == 0 or not np.isfinite(data).all():
        raise ValueError("expected finite time-by-channel data")
    return data


def _loader(data, mean, std, window, batch_size, shuffle):
    scaled = ((data - mean) / std).astype(np.float32)
    count = len(scaled) - window
    if count <= 0:
        windows = np.empty((0, window, scaled.shape[1]), dtype=np.float32)
        targets = np.empty((0, scaled.shape[1]), dtype=np.float32)
    else:
        windows = np.stack([scaled[i:i + window] for i in range(count)])
        targets = scaled[window:]
    dataset = TensorDataset(torch.from_numpy(windows), torch.from_numpy(targets))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def score(module, probe):
    """Run the controller-bound official FREQ_ATT implementation.

    ``probe`` accepts ``values`` and optionally ``train``. The returned array
    has one score per value timestamp.
    """
    values = _array(probe["values"])
    train = _array(probe.get("train", probe["values"]))
    window, batch_size, epochs = 16, 128, 10
    if len(train) <= window:
        raise ValueError("training data must contain more than 16 points")
    if train.shape[1] != values.shape[1]:
        raise ValueError("training and value channel counts differ")

    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    training = _loader(train, mean, std, window, batch_size, shuffle=True)
    validation = _loader(train, mean, std, window, batch_size, shuffle=False)
    testing = _loader(values, mean, std, window, batch_size, shuffle=False)

    seed = 0
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = module.FREQ_ATT(
        n_features=train.shape[1], window_size=window, out_dim=train.shape[1],
        kernel_size=3, forecast_n_layers=1, dropout=0.2,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0)
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")

    report_progress("probe fit start", device="cpu", epoch=0, epochs=epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        for x, target in progress_iter(training, "probe fit", unit="batch",
                                       total=len(training), device="cpu",
                                       epoch=epoch, epochs=epochs):
            optimizer.zero_grad(set_to_none=True)
            prediction, _ = model(x)
            loss = torch.mean((prediction - target) ** 2)
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss, seen = 0.0, 0
        with torch.no_grad():
            for x, target in progress_iter(validation, "probe validate", unit="batch",
                                           total=len(validation), device="cpu",
                                           epoch=epoch, epochs=epochs):
                prediction, _ = model(x)
                total_loss += float(torch.mean((prediction - target) ** 2)) * len(x)
                seen += len(x)
        validation_loss = total_loss / max(seen, 1)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    report_progress("probe fit complete", device="cpu", epoch=epochs, epochs=epochs)
    scores = np.zeros(len(values), dtype=np.float64)
    offset = window
    report_progress("probe score start", device="cpu")
    with torch.no_grad():
        for x, target in progress_iter(testing, "probe score", unit="batch",
                                       total=len(testing), device="cpu"):
            prediction, _ = model(x)
            batch_scores = torch.mean((prediction - target) ** 2, dim=1)
            batch_values = batch_scores.detach().cpu().numpy().astype(np.float64)
            scores[offset:offset + len(batch_values)] = batch_values
            offset += len(batch_values)
    report_progress("probe score complete", device="cpu")
    return scores
