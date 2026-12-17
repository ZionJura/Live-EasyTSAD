"""Array-level bridge to the retained official multivariate HCFM source.

``module`` is the controller-bound upstream module (or its namespace); ``probe``
contains ``train``, ``values`` and optionally ``params``. No adapter model is
used here: fitting, component scoring and overlap projection call upstream.
"""
from copy import deepcopy

import numpy as np
import torch

from EasyTSAD.Runtime.Progress import report_progress


def score(module, probe):
    def get(name):
        return module[name] if isinstance(module, dict) else getattr(module, name)

    cfg = deepcopy(get("dataspace_cfg"))
    params = dict(probe.get("params", {}))
    for key, value in params.items():
        if hasattr(cfg, key) and key != "hcfm_transport_rank":
            setattr(cfg, key, value)
    cfg.fast_dev_run = False
    cfg.window, cfg.stride = int(cfg.window), int(cfg.stride)
    if cfg.window < 2 or cfg.window % 2 or cfg.stride < 1:
        raise ValueError("HCFM requires an even window and a positive stride")

    def array(value):
        x = np.asarray(value, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or not len(x):
            raise ValueError("HCFM expects nonempty [T] or [T,C] arrays")
        return x

    train, values = array(probe["train"]), array(probe["values"])
    if train.shape[1] != values.shape[1]:
        raise ValueError("HCFM train and test channel counts differ")
    info = probe.get("info", {}) or {}
    dataset = str(info.get("dataset", info.get("dataset_id", ""))).lower()
    if dataset in {"gecco", "nips_ts_gecco"}:
        train, values = train[:, 1:], values[:, 1:]
    train, values, _ = get("drop_flat_and_optionally_binary_features")(train, values, cfg, dataset_id=dataset)
    if train.shape[1] == 0:
        raise ValueError("HCFM feature screening removed all channels")
    with np.errstate(invalid="ignore", divide="ignore"):
        center, scale = np.nanmean(train, axis=0), np.nanstd(train, axis=0)
    center = np.nan_to_num(center, nan=0.0, posinf=0.0, neginf=0.0)
    scale = np.maximum(np.nan_to_num(scale, nan=0.001, posinf=0.001, neginf=0.001), 0.001)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def windows(x):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = np.clip((x - center) / scale, -10.0, 10.0).astype(np.float32)
        if len(x) < cfg.window:
            raise ValueError("HCFM requires a complete window")
        starts = np.arange(0, len(x) - cfg.window + 1, cfg.stride)
        return torch.as_tensor(np.stack([x[s:s + cfg.window].T for s in starts]), dtype=torch.float32, device=device), starts

    cfg.channels, cfg.length = train.shape[1], cfg.window
    cfg.flat_dim = cfg.channels * cfg.length
    cfg.data_shape = (cfg.channels, cfg.length)
    rank = params.get("hcfm_transport_rank", "auto")
    cfg.hcfm_transport_rank = max(1, min(32, cfg.flat_dim // 4)) if rank in (None, "auto") else int(rank)
    get("seed_everything")(cfg.seed, deterministic=cfg.deterministic)
    train_windows, _ = windows(train)
    test_windows, starts = windows(values)
    n = min(len(train_windows), max(cfg.calibration_min, min(cfg.calibration_max, round(cfg.calibration_fraction * len(train_windows)))))
    indices = np.sort(np.random.default_rng(cfg.seed).choice(len(train_windows), size=n, replace=False))
    report_progress("official_fit_start")
    model, _ = get("train_data_hcfm")(train_windows, cfg)
    report_progress("official_fit_complete")
    name = params.get("score", "cnf_base_plus_compression_trapz")
    extra = name in {"compression_div_abs", "compression_div_pos", "compression_div_neg", "compression_div_sq"}

    def run_score(x, phase):
        report_progress(phase + "_start")
        result = get("score_data_hcfm")(model, x, cfg.hcfm_component_score_batch_size, cfg, "HCFM probe", compute_extra_compression_variants=extra)
        report_progress(phase + "_complete")
        return result[name].detach().cpu().numpy().astype(np.float64)

    calibration = run_score(train_windows[torch.as_tensor(indices, device=device)], "official_calibration")
    test_score = run_score(test_windows, "official_scoring")
    _, calibrated, _ = get("standardize_dataspace_score")(calibration, test_score, mode="robust", floor=1e-3)
    return get("window_scores_to_points")(calibrated, starts, len(values), cfg.window, mode="mean")
