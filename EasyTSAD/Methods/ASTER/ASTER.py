"""EasyTSAD adapter for the official ASTER detector."""
from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


class _Windows(Dataset):
    def __init__(self, values: np.ndarray, size: int):
        if len(values) < size:
            raise ValueError("ASTER requires at least seq_len observations")
        self.values = np.ascontiguousarray(values, dtype=np.float32)
        self.size = size

    def __len__(self):
        return len(self.values) - self.size + 1

    def __getitem__(self, index):
        return torch.from_numpy(self.values[index:index + self.size])


class ASTER(BaseMethod):
    """Latent pseudo-anomaly generation with the released ASTER model."""

    def __init__(self, params: dict):
        super().__init__()
        self.params = dict(params)
        p = self.params
        self.seq_len = int(p.get("seq_len", 4))
        self.batch_size = int(p.get("batch_size", 64))
        self.epochs = int(p.get("num_epochs", 100))
        self.lr = float(p.get("lr", 0.001))
        self.llm_dim = int(p.get("llm_dim", 768))
        self.patience = int(p.get("patience", 1000))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler = StandardScaler()
        self.model = None
        self._scores = None
        self.channels = None

    @staticmethod
    def _array(values):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[1] == 0:
            raise ValueError("ASTER expects time-major numeric data")
        if not np.isfinite(x).all():
            raise ValueError("ASTER input contains nonfinite values")
        return np.ascontiguousarray(x)

    def _upstream_model(self):
        root = Path(__file__).resolve().parent / "upstream"
        model_dir = root / "ts_benchmark" / "baselines" / "LLM" / "model"
        submodules = model_dir.parent / "submodules"
        # The upstream LLM package eagerly imports its sibling model wrappers.
        # Those wrappers use top-level imports relative to their own directories.
        paths = (root, model_dir, submodules / "UniTime", submodules / "LLMMixer")
        for path in map(str, paths):
            if path not in sys.path:
                sys.path.insert(0, path)
        from ts_benchmark.baselines.LLM.model.ASTER_model import ASTERModel
        config = SimpleNamespace(seq_len=self.seq_len, llm_dim=self.llm_dim,
                                 c_out=self.channels)
        checkpoint = Path(__file__).resolve().parent / "pretrained" / "gpt2"
        if not (checkpoint / "config.json").is_file() or not (checkpoint / "model.safetensors").is_file():
            return ASTERModel(config)

        # Keep the official GPT-2 architecture and LoRA path while loading the
        # verified checkpoint from this method's own directory.
        from ts_benchmark.baselines.LLM.model import ASTER as upstream
        original_path = upstream.GPT2._PRETRAINED_PATH
        upstream.GPT2._PRETRAINED_PATH = property(lambda _: str(checkpoint))
        try:
            return ASTERModel(config)
        finally:
            upstream.GPT2._PRETRAINED_PATH = original_path

    def _loader(self, values, shuffle):
        return DataLoader(_Windows(values, self.seq_len), batch_size=self.batch_size,
                          shuffle=shuffle, drop_last=False, num_workers=0)

    def train_valid_phase(self, tsTrain):
        seed = int(self.params.get("seed", 2021))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        raw = self._array(tsTrain.train)
        self.channels = raw.shape[1]
        if self.seq_len < 1 or self.batch_size < 1 or self.epochs < 1:
            raise ValueError("ASTER seq_len, batch_size, and num_epochs must be positive")
        split = int(np.floor(0.8 * len(raw)))
        if split < self.seq_len or len(raw) - split < self.seq_len:
            raise ValueError("ASTER training data must provide windows in both splits")

        report_progress("fit scaler", device=self.device)
        self.scaler.fit(raw[:split])
        train = self.scaler.transform(raw[:split]).astype(np.float32)
        valid = self.scaler.transform(raw[split:]).astype(np.float32)
        report_progress("fit scaler complete", device=self.device)
        train_loader = self._loader(train, shuffle=True)
        valid_loader = self._loader(valid, shuffle=False)

        self.model = self._upstream_model().to(self.device)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)
        criterion = nn.BCEWithLogitsLoss()
        report_progress("fit_start", device=self.device, epoch=0, epochs=self.epochs)

        # The released EarlyStopping helper replaces its checkpoint each epoch;
        # retaining the final state therefore matches the effective last-epoch protocol.
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch in progress_iter(train_loader, "fit", unit="batch",
                                       total=len(train_loader), device=self.device,
                                       epoch=epoch, epochs=self.epochs):
                batch = batch.to(self.device).float()
                optimizer.zero_grad()
                logits, targets, auxiliary_loss = self.model(batch)
                loss = auxiliary_loss + criterion(logits, targets)
                loss.backward()
                optimizer.step()

            self.model.eval()
            report_progress("validate_start", unit="batch", completed=0,
                            total=len(valid_loader), device=self.device,
                            epoch=epoch, epochs=self.epochs)
            with torch.no_grad():
                for batch in progress_iter(valid_loader, "validate", unit="batch",
                                            total=len(valid_loader), device=self.device,
                                            epoch=epoch, epochs=self.epochs):
                    batch = batch.to(self.device).float()
                    logits, targets, auxiliary_loss = self.model(batch)
                    criterion(logits, targets) + auxiliary_loss
            report_progress("validate_complete", device=self.device,
                            epoch=epoch, epochs=self.epochs)
        report_progress("fit_complete", device=self.device, epoch=self.epochs,
                        epochs=self.epochs)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("ASTER must be trained before scoring")
        raw = self._array(tsData.test)
        if raw.shape[1] != self.channels:
            raise ValueError("ASTER test channel count differs from training")
        if len(raw) == 0:
            self._scores = np.empty(0, dtype=np.float64)
            return
        values = self.scaler.transform(raw).astype(np.float32)
        if len(values) < self.seq_len:
            pad = np.repeat(values[:1], self.seq_len - len(values), axis=0)
            values = np.concatenate((pad, values), axis=0)
        loader = self._loader(values, shuffle=False)
        scores = []
        report_progress("score_start", device=self.device)
        self.model.eval()
        with torch.no_grad():
            for batch in progress_iter(loader, "score", unit="batch", total=len(loader),
                                        device=self.device):
                logits, _, _ = self.model(batch.to(self.device).float())
                scores.append(logits[:len(batch)].detach().cpu().numpy().reshape(-1))
        window_scores = np.concatenate(scores).astype(np.float64)
        if len(raw) < self.seq_len:
            aligned = np.repeat(window_scores[0], len(raw))
        else:
            aligned = np.empty(len(raw), dtype=np.float64)
            aligned[:self.seq_len - 1] = window_scores[0]
            aligned[self.seq_len - 1:] = window_scores
        if not np.isfinite(aligned).all():
            raise ValueError("ASTER produced nonfinite anomaly scores")
        self._scores = aligned
        report_progress("score_complete", device=self.device)

    def anomaly_score(self) -> np.ndarray:
        if self._scores is None:
            raise RuntimeError("ASTER scores are unavailable; call test_phase first")
        return self._scores
