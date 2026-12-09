"""EasyTSAD adapter for the official multivariate HCFM implementation."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import torch

from .. import BaseMethod
from ...Runtime.Progress import report_progress


def _load_upstream():
    """Load notebook definitions without executing its CLI or experiments."""
    src = Path(__file__).resolve().parent / "upstream" / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    path = src / "run_multivariate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    for node in tree.body:
        if 77 <= node.lineno <= 127 and isinstance(node, (ast.Import, ast.ImportFrom, ast.Try, ast.FunctionDef)):
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "dataspace_cfg" for t in node.targets):
            if node.lineno == 133:
                nodes.append(node)
        elif node.lineno >= 344 and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nodes.append(node)
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    namespace = {"__name__": "hcfm_upstream_definitions", "__file__": str(path)}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


class HCFM(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.score_name = self.params.get("score", "cnf_base_plus_compression_trapz")
        self._scores = None

    @staticmethod
    def _array(values):
        x = np.asarray(values, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or not len(x):
            raise ValueError("HCFM expects nonempty time-major [T] or [T, C] arrays")
        return x

    def _windows(self, x):
        w, stride = self.cfg.window, self.cfg.stride
        if len(x) < w:
            raise ValueError(f"HCFM requires at least {w} points, got {len(x)}")
        starts = np.arange(0, len(x) - w + 1, stride)
        windows = np.stack([x[s:s + w].T for s in starts])
        return torch.as_tensor(windows, dtype=torch.float32, device=self.device), starts

    def _scale(self, x):
        x = x[:, self.keep]
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip((x - self.center) / self.scale, -10.0, 10.0).astype(np.float32)

    def _score_windows(self, windows, step):
        def progress(completed, total):
            report_progress(step, unit="batch", completed=completed, total=total)

        result = self.upstream["score_data_hcfm"](
            self.model, windows, self.cfg.hcfm_component_score_batch_size, self.cfg,
            "HCFM", compute_extra_compression_variants=(self.score_name in {
                "compression_div_abs", "compression_div_pos", "compression_div_neg", "compression_div_sq"}),
            progress=progress,
        )
        if self.score_name not in result:
            raise ValueError(f"Unsupported HCFM score {self.score_name!r}; available: {sorted(result)}")
        return result[self.score_name].detach().cpu().numpy().astype(np.float64)

    def train_valid_phase(self, tsTrain):
        self.upstream = _load_upstream()
        cfg = self.upstream["dataspace_cfg"]
        for key, value in self.params.items():
            if hasattr(cfg, key) and key != "hcfm_transport_rank":
                setattr(cfg, key, value)
        cfg.fast_dev_run = False
        cfg.window = int(cfg.window)
        cfg.stride = int(cfg.stride)
        if cfg.window < 2 or cfg.window % 2 or cfg.stride < 1:
            raise ValueError("HCFM requires a positive stride and an even window of at least 2")
        train = self._array(tsTrain.train)
        test = self._array(tsTrain.test)
        if train.shape[1] != test.shape[1]:
            raise ValueError("HCFM train and test channel counts differ")
        self.input_channels = train.shape[1]
        keep = np.ones(self.input_channels, dtype=bool)
        info = getattr(tsTrain, "info", {}) or {}
        dataset = str(info.get("dataset", info.get("dataset_id", ""))).lower()
        if dataset in {"gecco", "nips_ts_gecco"}:
            keep[0] = False
        if cfg.multivar_drop_flat_features:
            for j in np.flatnonzero(keep):
                a = np.concatenate((train[:, j], test[:, j]))
                a = a[np.isfinite(a)]
                if not len(a) or np.max(a) - np.min(a) <= cfg.multivar_flat_feature_tol:
                    keep[j] = False
        if not keep.any():
            raise ValueError("HCFM feature screening removed all channels")
        self.keep = keep
        raw = train[:, keep]
        with np.errstate(invalid="ignore", divide="ignore"):
            center = np.nanmean(raw, axis=0)
            scale = np.nanstd(raw, axis=0)
        self.center = np.nan_to_num(center, nan=0.0, posinf=0.0, neginf=0.0)
        scale = np.nan_to_num(scale, nan=0.001, posinf=0.001, neginf=0.001)
        self.scale = np.maximum(scale, 0.001)
        cfg.channels = int(keep.sum())
        cfg.length = cfg.window
        cfg.flat_dim = cfg.channels * cfg.length
        cfg.data_shape = (cfg.channels, cfg.length)
        rank = self.params.get("hcfm_transport_rank", "auto")
        cfg.hcfm_transport_rank = max(1, min(32, cfg.flat_dim // 4)) if rank in (None, "auto") else int(rank)
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        report_progress("prepare_windows")
        self.upstream["seed_everything"](cfg.seed, deterministic=cfg.deterministic)
        train_windows, _ = self._windows(self._scale(train))
        n = min(len(train_windows), max(cfg.calibration_min, min(cfg.calibration_max, round(cfg.calibration_fraction * len(train_windows)))))
        indices = np.sort(np.random.default_rng(cfg.seed).choice(len(train_windows), size=n, replace=False))
        def progress(completed, total):
            report_progress("fit_hcfm", unit="iteration", completed=completed, total=total)

        self.model, _ = self.upstream["train_data_hcfm"](train_windows, cfg, progress=progress)
        calibration = self._score_windows(train_windows[torch.as_tensor(indices, device=self.device)], "calibrate")
        self.score_center = float(np.median(calibration))
        q25, q75 = np.quantile(calibration, [0.25, 0.75])
        self.score_scale = max(float(q75 - q25), 1e-3)

    def test_phase(self, tsData):
        report_progress("prepare_windows")
        test = self._array(tsData.test)
        if test.shape[1] != self.input_channels:
            raise ValueError("HCFM test channel count differs from training")
        windows, starts = self._windows(self._scale(test))
        scores = (self._score_windows(windows, "score_windows") - self.score_center) / self.score_scale
        sums = np.zeros(len(test) + 1, dtype=np.float64)
        counts = np.zeros(len(test) + 1, dtype=np.int64)
        np.add.at(sums, starts, scores)
        np.add.at(sums, starts + self.cfg.window, -scores)
        np.add.at(counts, starts, 1)
        np.add.at(counts, starts + self.cfg.window, -1)
        self._scores = np.cumsum(sums[:-1]) / np.maximum(1, np.cumsum(counts[:-1]))

    def anomaly_score(self):
        return self._scores
