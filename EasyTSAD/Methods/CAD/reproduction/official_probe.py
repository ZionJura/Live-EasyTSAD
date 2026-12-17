"""Dynamic comparison bridge for the retained official CAD implementation.

The controller supplies ``module`` when it has already imported the official
module; otherwise this bridge loads ``upstream/model.py``.  The bridge owns
only input binding, deterministic fitting, and score alignment.  CAD's model
and loss remain in the retained upstream source.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import random
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "upstream"))


def _official(module: Any):
    if module is not None and hasattr(module, "MMoE"):
        return module
    if isinstance(module, str):
        return importlib.import_module(module)
    name = "cad_official_model"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "model.py"))
        if spec is None or spec.loader is None:
            raise ImportError("unable to load retained CAD upstream/model.py")
        loaded = importlib.util.module_from_spec(spec)
        sys.path.insert(0, _ROOT)
        try:
            sys.modules[name] = loaded
            spec.loader.exec_module(loaded)
        finally:
            if sys.path[0] == _ROOT:
                sys.path.pop(0)
    return sys.modules[name]


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _array(value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("CAD probe arrays must be finite time-major [time, channels] values")
    return np.ascontiguousarray(array)


def _windows(values: np.ndarray, window: int, horizon: int):
    count = max(len(values) - window - horizon + 1, 0)
    if count == 0:
        raise ValueError("CAD probe values are shorter than window + horizon")
    x = np.stack([values[i:i + window] for i in range(count)])
    y = np.stack([values[i + window + horizon - 1] for i in range(count)])[:, None, :]
    return torch.from_numpy(x), torch.from_numpy(y)


def score(module, probe):
    """Fit and score the official CAD model for a deterministic probe.

    ``probe`` accepts ``train`` and ``values`` arrays plus optional official
    hyperparameters: ``window``, ``horizon``/``horize``, ``epochs``,
    ``batch_size``, ``criterion``, and ``seed``.  The returned array has one
    score for each target timestamp, aligned to ``values[window+horizon-1:]``.
    """
    probe = dict(probe or {})
    train = _array(probe["train"])
    values = _array(probe.get("values", probe.get("test")))
    if train.shape[1] != values.shape[1]:
        raise ValueError("CAD probe train and values channel counts must match")

    window = int(probe.get("window", 16))
    horizon = int(probe.get("horizon", probe.get("horize", 1)))
    batch_size = int(probe.get("batch_size", 128))
    epochs = int(probe.get("epochs", 1))
    seed = int(probe.get("seed", 2023))
    if window < 1 or horizon < 1 or batch_size < 1 or epochs < 1:
        raise ValueError("CAD probe window, horizon, batch_size, and epochs must be positive")

    _seed(seed)
    hp = SimpleNamespace(
        n_multiv=train.shape[1], n_kernel=int(probe.get("n_kernel", 16)),
        window=window, num_experts=int(probe.get("num_experts", 5)),
        experts_out=int(probe.get("experts_out", 128)),
        experts_hidden=int(probe.get("experts_hidden", 256)),
        towers_hidden=int(probe.get("towers_hidden", 32)),
        criterion=probe.get("criterion", "l2"),
        exp_dropout=float(probe.get("exp_dropout", 0.2)),
        tow_dropout=float(probe.get("tow_dropout", 0.1)),
        conv_dropout=float(probe.get("conv_dropout", 0.1)),
        sg_ratio=float(probe.get("sg_ratio", 0.7)),
        lr=float(probe.get("lr", 0.001)),
    )
    official = _official(module)
    model = official.MMoE(hp, seed=seed)
    model.train()
    x_train, y_train = _windows(train, window, horizon)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    for _ in range(epochs):
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = model.loss(y_batch, model(x_batch))
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    x_values, y_values = _windows(values, window, horizon)
    with torch.no_grad():
        predictions = model(x_values)
        error = (y_values - predictions).abs()
        if hp.criterion == "l2":
            error = error.pow(2)
        return error.mean(dim=(1, 2)).cpu().numpy()
