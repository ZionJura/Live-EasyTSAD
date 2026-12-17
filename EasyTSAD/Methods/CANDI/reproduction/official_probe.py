"""Bridge deterministic arrays to the retained official CANDI MLP."""

from pathlib import Path
import importlib.util

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def score(module, probe):
    """Fit the official MLP on training windows and score aligned test windows."""
    train = np.asarray(probe["train"], dtype=np.float32)
    values = np.asarray(probe["values"], dtype=np.float32)
    if train.ndim == 1:
        train = train[:, None]
    if values.ndim == 1:
        values = values[:, None]
    if train.ndim != 2 or values.ndim != 2 or train.shape[1] != values.shape[1]:
        raise ValueError("CANDI probe train and values must have matching feature counts")

    source = Path(module.__file__).resolve()
    root = next(p for p in (source.parent, *source.parents) if (p / "config.py").is_file())
    spec = importlib.util.spec_from_file_location("_candi_probe_config", root / "config.py")
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    cfg = config.get_cfg()
    cfg.DATA.N_VAR = train.shape[1]
    params = probe.get("params", {})
    if "window_size" in params:
        cfg.DATA.WIN_SIZE = int(params["window_size"])
    if "epochs" in params:
        cfg.SOLVER.MAX_EPOCH = int(params["epochs"])
    if "batch_size" in params:
        cfg.TRAIN.BATCH_SIZE = int(params["batch_size"])
    window = int(cfg.DATA.WIN_SIZE)
    split = int(len(train) * cfg.DATA.TRAIN_RATIO)
    if split < window or len(values) < window:
        raise ValueError("CANDI probe arrays are shorter than the configured window")
    scaler = StandardScaler().fit(train[:split])
    train = scaler.transform(train[:split]).astype(np.float32)
    values = scaler.transform(values).astype(np.float32)

    def windows(array, step):
        return torch.from_numpy(np.stack([array[i:i + window] for i in range(0, len(array) - window + 1, step)]))

    seed = int(probe.get("seed", 0))
    torch.manual_seed(seed)
    model = module.MLP(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    loader = DataLoader(TensorDataset(windows(train, int(cfg.DATA.TRAIN_STEP))), batch_size=int(cfg.TRAIN.BATCH_SIZE), shuffle=True)
    model.train()
    for _ in range(int(cfg.SOLVER.MAX_EPOCH)):
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(batch), batch)
            loss.backward()
            if cfg.SOLVER.GRADIENT_CLIP:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.SOLVER.GRADIENT_CLIP_NORM)
            optimizer.step()
    model.eval()
    step = int(cfg.DATA.TEST_STEP)
    with torch.no_grad():
        scores = model.get_anomaly_scores(windows(values, step)).detach().cpu().numpy().reshape(-1)
    positions = np.arange(len(scores)) * step + window - 1
    return np.interp(np.arange(len(values)), positions, scores)
