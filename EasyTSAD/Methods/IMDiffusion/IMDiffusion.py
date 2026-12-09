"""EasyTSAD integration of ImDiffusion.

The neural network and diffusion process are imported from the official source in
``upstream``.  This file supplies only the array based training and evaluation
adapter required by EasyTSAD.
"""

from __future__ import annotations

import logging
import os
import random
import sys
from typing import Any, Dict, List

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils import get_total_norm
from torch.utils.data import DataLoader, Dataset, random_split

from .. import BaseMethod
from ...Runtime.Progress import report_progress


_UPSTREAM = os.path.join(os.path.dirname(__file__), "upstream")
if _UPSTREAM not in sys.path:
    sys.path.insert(0, _UPSTREAM)
from main_model import CSDI_Physio  # noqa: E402


class _WindowDataset(Dataset):
    def __init__(self, values: np.ndarray, window: int, split: int, scale: float):
        self.values = torch.as_tensor(values, dtype=torch.float32) * scale
        self.window = window
        self.split = split
        if len(self.values) <= window:
            padded = torch.nn.functional.pad(
                self.values, (0, 0, 0, window + 1 - len(self.values)), mode="replicate"
            )
            self.values = padded
        self.starts = list(range(0, len(self.values) - window, 1))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        start = self.starts[index]
        data = self.values[start : start + self.window]
        mask = torch.ones_like(data)
        gt = torch.zeros_like(data)
        step = max(1, self.window // self.split)
        strategy = random.randrange(2)
        for block, begin in enumerate(range(0, self.window, step)):
            if (block % 2 == 0) == (strategy == 0):
                gt[begin : min(begin + step, self.window)] = 1
        return {
            "observed_data": data,
            "observed_mask": mask,
            "gt_mask": gt,
            "timepoints": torch.arange(self.window, dtype=torch.float32),
            "strategy_type": torch.tensor(strategy, dtype=torch.long),
        }


def _as_channels(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"IMDiffusion expects [time, channels], got {array.shape}")
    return array


class IMDiffusion(BaseMethod):
    """Imputation diffusion detector using the official ImDiffusion network."""

    def __init__(self, params: dict) -> None:
        super().__init__()
        section = params.get("Model_Params", {}).get("Default", params)
        self.window = int(section.get("window_length", 100))
        self.batch_size = int(section.get("batch_size", 12))
        self.epochs = int(section.get("epochs", 500))
        self.lr = float(section.get("learning_rate", section.get("lr", 1e-3)))
        self.scale = float(section.get("input_scaling", 20.0))
        self.split = int(section.get("train_split", 10))
        self.patience = int(section.get("early_stopping_patience", 5))
        self.seed = int(section.get("seed", 1))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self._anomaly_score = None

    def _make_model(self, channels: int) -> CSDI_Physio:
        config = {
            "diffusion": {
                "layers": 4,
                "channels": 64,
                "nheads": 8,
                "diffusion_embedding_dim": 128,
                "beta_start": 0.0001,
                "beta_end": 0.5,
                "num_steps": 50,
                "schedule": "quad",
            },
            "model": {
                "is_unconditional": True,
                "timeemb": 128,
                "featureemb": 16,
                "target_strategy": "random",
            },
        }
        return CSDI_Physio(config, self.device, target_dim=channels, ratio=self.scale and 0.7).to(self.device)

    @staticmethod
    def _loader_batch(dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    # The fused CUDA attention backward can generate non-finite gradients on
    # benchmark inputs multiplied by the upstream scale. The math backend
    # computes the same attention without changing the data or optimizer.
    @sdpa_kernel(SDPBackend.MATH)
    def train_valid_phase(self, tsTrain) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        train = _as_channels(tsTrain.train)
        dataset = _WindowDataset(train, self.window, self.split, self.scale)
        if not len(dataset):
            raise ValueError("IMDiffusion needs at least one training window")
        n_valid = max(1, int(0.05 * len(dataset))) if len(dataset) > 1 else 0
        n_train = len(dataset) - n_valid
        if n_train == 0:
            n_train, n_valid = len(dataset), 0
        generator = torch.Generator().manual_seed(self.seed)
        train_set, valid_set = random_split(dataset, [n_train, n_valid], generator=generator)
        train_loader = self._loader_batch(train_set, self.batch_size, True)
        valid_loader = self._loader_batch(valid_set, self.batch_size, False) if n_valid else None

        self.model = self._make_model(train.shape[1])
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-6)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[int(0.75 * self.epochs), int(0.9 * self.epochs)], gamma=0.1
        )
        best = float("inf")
        stale = 0
        best_state = None
        failure = None
        for epoch in range(1, self.epochs + 1):
            report_progress("fit", unit="batch", completed=0, total=len(train_loader),
                            epoch=epoch, epochs=self.epochs)
            self.model.train()
            for batch_index, batch in enumerate(train_loader, 1):
                optimizer.zero_grad()
                loss = self.model({k: v.to(self.device) for k, v in batch.items()})
                if not torch.isfinite(loss):
                    failure = f"non-finite loss at epoch {epoch}, batch {batch_index}"
                    break
                loss.backward()
                gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
                if not torch.isfinite(get_total_norm(gradients, norm_type=float("inf"))):
                    failure = f"non-finite gradient at epoch {epoch}, batch {batch_index}"
                    break
                optimizer.step()
                report_progress("fit", unit="batch", completed=batch_index, total=len(train_loader),
                                epoch=epoch, epochs=self.epochs)
            if failure:
                break
            scheduler.step()
            if valid_loader is None:
                continue
            self.model.eval()
            total = 0.0
            count = 0
            report_progress("validate", unit="batch", completed=0, total=len(valid_loader),
                            epoch=epoch, epochs=self.epochs)
            with torch.no_grad():
                for batch in valid_loader:
                    value = self.model(
                        {k: v.to(self.device) for k, v in batch.items()}, is_train=0
                    )
                    total += float(value.item())
                    count += 1
                    report_progress("validate", unit="batch", completed=count, total=len(valid_loader),
                                    epoch=epoch, epochs=self.epochs)
            score = total / max(1, count)
            if not np.isfinite(score):
                failure = f"non-finite validation loss at epoch {epoch}"
                break
            if score < best:
                best, stale = score, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                stale += 1
                if stale > self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
            if failure:
                logging.getLogger("logger").warning("IMDiffusion restored a validated checkpoint after %s", failure)
                report_progress("restore_finite_checkpoint", epoch=epoch, epochs=self.epochs)
        elif failure:
            self.model = None
            raise FloatingPointError(f"IMDiffusion {failure} before a valid checkpoint")

    @sdpa_kernel(SDPBackend.MATH)
    def test_phase(self, tsData) -> None:
        if self.model is None:
            raise RuntimeError("IMDiffusion must be trained before test_phase")
        values = _as_channels(tsData.test)
        length, channels = values.shape
        if length == 0:
            self._anomaly_score = np.empty(0, dtype=np.float32)
            return
        starts = list(range(0, max(1, length - self.window + 1), 50))
        final_start = max(0, length - self.window)
        if starts[-1] != final_start:
            starts.append(final_start)
        sums = np.zeros(length, dtype=np.float64)
        counts = np.zeros(length, dtype=np.float64)
        self.model.eval()
        batches = (len(starts) + self.batch_size - 1) // self.batch_size
        report_progress("impute", unit="batch", completed=0, total=2 * batches)
        with torch.no_grad():
            for strategy in (0, 1):
                windows: List[torch.Tensor] = []
                indexes: List[int] = []
                for start in starts:
                    window = values[start : start + self.window]
                    valid = len(window)
                    if valid < self.window:
                        pad = np.repeat(window[-1:], self.window - valid, axis=0)
                        window = np.concatenate([window, pad], axis=0)
                    windows.append(torch.as_tensor(window * self.scale, dtype=torch.float32))
                    indexes.append((start, valid))
                for offset in range(0, len(windows), self.batch_size):
                    data = torch.stack(windows[offset : offset + self.batch_size])
                    batch_size = data.shape[0]
                    mask = torch.ones_like(data)
                    target = torch.zeros_like(data)
                    step = max(1, self.window // 4)
                    for block, begin in enumerate(range(0, self.window, step)):
                        if (block % 2 == 0) == (strategy == 0):
                            target[:, begin : min(begin + step, self.window)] = 1
                    batch = {
                        "observed_data": data,
                        "observed_mask": mask,
                        "gt_mask": target,
                        "timepoints": torch.arange(self.window, dtype=torch.float32).repeat(batch_size, 1),
                        "strategy_type": torch.full((batch_size,), strategy, dtype=torch.long),
                    }
                    output = self.model.get_middle_evaluate(
                        {k: v.to(self.device) for k, v in batch.items()}, 1
                    )
                    observed = output[1]
                    middle = output[5][:, 0].to(self.device)
                    target_mask = output[2]
                    error = torch.abs(observed - middle) * target_mask
                    point_error = error.sum(dim=1).cpu().numpy()
                    covered = target_mask.sum(dim=1).cpu().numpy()
                    for local, (start, valid) in enumerate(indexes[offset : offset + len(point_error)]):
                        end = min(length, start + valid)
                        span = end - start
                        if span > 0:
                            sums[start:end] += point_error[local, :span] / 2.0
                            counts[start:end] += (covered[local, :span] > 0).astype(float) / 2.0
                    report_progress("impute", unit="batch",
                                    completed=strategy * batches + offset // self.batch_size + 1,
                                    total=2 * batches)
        self._anomaly_score = (sums / np.maximum(counts, 1.0)).astype(np.float32)
        if not np.isfinite(self._anomaly_score).all():
            raise ValueError("IMDiffusion produced non-finite anomaly scores")

    def anomaly_score(self) -> np.ndarray:
        if self._anomaly_score is None:
            raise RuntimeError("test_phase has not been called")
        return self._anomaly_score
