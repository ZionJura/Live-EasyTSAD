"""Thin dynamic bridge to the retained official AxonAD detector."""
import random

import numpy as np
import torch

from EasyTSAD.Runtime.Progress import report_progress


def _array(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim == 1:
        result = result[:, None]
    if result.ndim != 2 or result.shape[1] == 0 or not np.isfinite(result).all():
        raise ValueError(f"AxonAD {name} must be a finite [time, channels] array")
    return result


def score(module, probe):
    """Fit the bound official implementation and return its aligned scores."""
    values = _array(probe["values"], "values")
    train = _array(probe.get("train", probe["values"]), "train")
    if train.shape[1] != values.shape[1]:
        raise ValueError("AxonAD train and values must have matching channels")

    params = dict(probe.get("params", {}))
    seed = int(params.pop("seed", 2024))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # The official fit constructs both datasets and cannot stack an empty
    # or incomplete validation segment.
    window = int(params.get("win_size", 100))
    validation_size = float(params.get("validation_size", 0.2))
    if window < 2 or not 0 < validation_size < 1:
        raise ValueError("AxonAD requires win_size >= 2 and 0 < validation_size < 1")
    split = int((1 - validation_size) * len(train))
    if split <= window or len(train) - split < window:
        raise ValueError("official AxonAD fit requires a training split larger than win_size and a validation split of at least win_size")
    if len(values) < window:
        raise ValueError("official AxonAD scoring requires at least win_size values")

    detector = module.TCNTransformer(feats=train.shape[1], **params)
    report_progress("official_fit_start", device=detector.device)
    detector.fit(train)
    report_progress("official_fit_complete", device=detector.device)
    report_progress("official_score_start", device=detector.device)
    result = np.asarray(detector.decision_function(values), dtype=np.float64)
    report_progress("official_score_complete", device=detector.device)
    if result.shape != (len(values),) or not np.isfinite(result).all():
        raise ValueError("official AxonAD returned invalid or misaligned anomaly scores")
    return result
