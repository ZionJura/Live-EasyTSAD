"""EasyTSAD integration for the official KAD-Disformer implementation."""
import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.src.models.KAD_Disformer import KAD_Disformer as UpstreamModel
from .upstream.src.utils.config import setup_seed
from .upstream.src.utils.dataset import KAD_DisformerTrainSet, KAD_DisformerTestSet


class KAD_Disformer(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.params = params
        device = "cuda:0" if os.environ.get("TSAD_REQUIRE_CUDA") == "1" else params.get("device", "cpu")
        self.device = torch.device(device)
        self.win_len = int(params.get("win_len", 20))
        self.seq_len = int(params.get("seq_len", 100))
        self.patch_size = int(params.get("patch_size", 20))
        if self.win_len != self.patch_size:
            raise ValueError("win_len must equal patch_size")
        self.test_stride = int(params.get("test_seq_stride", 1))
        if self.test_stride != 1:
            raise ValueError("Only test_seq_stride=1 has established score alignment")
        self.model = None
        self._score = None

    def _series(self, values):
        series = np.asarray(values)
        if series.ndim != 1:
            raise ValueError("KAD_Disformer requires a univariate one-dimensional series")
        if len(series) < self.win_len + self.seq_len - 1:
            raise ValueError("Series is shorter than win_len + seq_len - 1")
        return series

    def _new_model(self):
        p = self.params
        return UpstreamModel(
            heads=int(p.get("heads", 4)), d_model=int(p.get("d_model", 64)),
            patch_size=self.patch_size, dropout=float(p.get("dropout", 0.0)),
            forward_expansion=int(p.get("forward_expansion", 1)),
            encoder_num_layers=int(p.get("encoder_num_layers", 1)),
            decoder_num_layers=int(p.get("decoder_num_layers", 2)),
        ).to(self.device)

    def train_valid_phase(self, tsTrain):
        self._fit([tsTrain])

    def train_valid_phase_all_in_one(self, tsTrains):
        self._fit(list(tsTrains.values()))

    def _fit(self, training_series):
        p = self.params
        if not training_series:
            raise ValueError("At least one training series is required")
        setup_seed(int(p.get("seed", 2022)))
        self.model = self._new_model()
        self._score = None
        datasets = []
        for ts in progress_iter(training_series, "prepare training data", unit="series",
                                total=len(training_series), device=self.device):
            series = self._series(ts.train)
            datasets.append(KAD_DisformerTrainSet(
                series, self.win_len, self.seq_len,
                seq_stride=int(p.get("train_seq_stride", 10))))
        dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
        loader = DataLoader(dataset, batch_size=int(p.get("batch_size", 256)),
                            shuffle=bool(p.get("train_shuffle", True)),
                            drop_last=bool(p.get("drop_last", False)))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(p.get("lr", 0.001)))
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(p.get("lr_step_size", 5)),
            gamma=float(p.get("lr_gamma", 0.1)))
        criterion = nn.MSELoss()
        epochs = int(p.get("epochs", 10))
        self.model.train()
        for epoch in range(1, epochs + 1):
            for context, history, target in progress_iter(
                    loader, "fit", unit="batch", total=len(loader), device=self.device,
                    epoch=epoch, epochs=epochs):
                optimizer.zero_grad()
                output = self.model(context.to(self.device), history.to(self.device))
                loss = criterion(output, target.to(self.device))
                loss.backward()
                optimizer.step()
            scheduler.step()

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("KAD_Disformer must be trained before scoring")
        self._score = None
        series = self._series(tsData.test)
        raw = torch.tensor(series, dtype=torch.float32)
        report_progress("prepare scoring data", device=self.device)
        dataset = KAD_DisformerTestSet(raw, self.win_len, self.seq_len,
                                      seq_stride=self.test_stride)
        report_progress("scoring data ready", device=self.device)
        loader = DataLoader(dataset, batch_size=int(self.params.get("batch_size", 256)),
                            shuffle=False, drop_last=False)
        sums = np.zeros(len(series), dtype=np.float64)
        counts = np.zeros(len(series), dtype=np.int64)
        offsets = (np.arange(self.seq_len)[:, None] + np.arange(self.win_len)[None, :])
        start = 0
        self.model.eval()
        with torch.no_grad():
            for context, history in progress_iter(loader, "score", unit="batch",
                                                   total=len(loader), device=self.device):
                output = self.model(context.to(self.device), history.to(self.device)).cpu().numpy()
                indices = np.arange(start, start + len(output))[:, None, None] + offsets
                np.add.at(sums, indices.ravel(), output.ravel())
                np.add.at(counts, indices.ravel(), 1)
                start += len(output)
        reconstructed = np.full(len(series), np.nan)
        covered = counts > 0
        reconstructed[covered] = sums[covered] / counts[covered]
        self._score = np.abs(reconstructed - raw.numpy())

    def anomaly_score(self):
        return self._score
