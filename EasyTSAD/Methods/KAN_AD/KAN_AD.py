"""EasyTSAD adapter for the released KAN-AD implementation."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from EasyTSAD.DataFactory.TorchDataSet.PredictWindow import (
    UTSAllInOneDataset,
    UTSOneByOneDataset,
)
from EasyTSAD.Runtime.Progress import progress_iter, report_progress
from .upstream.kanad.kanad import KANAD


class KAN_AD(KANAD):
    def _dataset(self, data, phase, pooled=False):
        series = data.items() if pooled else ((None, data),)
        prepared = {}
        lengths = []
        for key, item in series:
            values = np.asarray(getattr(item, phase))
            if values.ndim != 1:
                raise ValueError(f"KAN_AD requires univariate {phase} data")
            if phase == "valid" and len(values) <= self.window:
                if len(values) == 0:
                    raise ValueError("KAN_AD validation data is empty")
                train = np.asarray(item.train)
                if train.ndim != 1:
                    raise ValueError("KAN_AD requires univariate training data for validation context")
                context = train[-self.window:]
                if len(context) + len(values) <= self.window:
                    raise ValueError(f"KAN_AD validation needs more preceding training context for window={self.window}")
                values = np.concatenate((context, values))
                item = SimpleNamespace(valid=values)
            lengths.append(len(values))
            prepared[key] = item
        if not any(length > self.window for length in lengths):
            raise ValueError(f"KAN_AD {phase} data needs at least one series longer than window={self.window}")
        report_progress(f"prepare {phase} windows", device=self.device)
        cls = UTSAllInOneDataset if pooled else UTSOneByOneDataset
        dataset = cls(prepared if pooled else prepared[None], phase, window_size=self.window)
        report_progress(f"prepared {phase} windows", unit="window", completed=len(dataset), total=len(dataset), device=self.device)
        return dataset

    def _fit(self, train, valid):
        train_loader = DataLoader(train, batch_size=self.batch_size, shuffle=True)
        valid_loader = DataLoader(valid, batch_size=self.batch_size, shuffle=False)
        for epoch in range(1, self.epochs + 1):
            self.model.train(mode=True)
            for x, target in progress_iter(train_loader, "training", unit="batch", total=len(train_loader), device=self.device, epoch=epoch, epochs=self.epochs):
                x, target = x.to(self.device), target.to(self.device)
                self.optimizer.zero_grad()
                loss = self.loss(self.model(x), target)
                loss.backward()
                self.optimizer.step()

            self.model.eval()
            avg_loss = 0
            with torch.no_grad():
                for x, target in progress_iter(valid_loader, "validation", unit="batch", total=len(valid_loader), device=self.device, epoch=epoch, epochs=self.epochs):
                    x, target = x.to(self.device), target.to(self.device)
                    avg_loss += self.loss(self.model(x), target).cpu().item()
            valid_loss = avg_loss / max(len(valid_loader), 1)
            self.scheduler.step()
            self.early_stopping(valid_loss, self.model)
            if self.early_stopping.early_stop:
                print("   Early stopping<<<")
                break

    def train_valid_phase(self, tsTrain):
        self._fit(self._dataset(tsTrain, "train"), self._dataset(tsTrain, "valid"))

    def train_valid_phase_all_in_one(self, tsTrains):
        self._fit(self._dataset(tsTrains, "train", True), self._dataset(tsTrains, "valid", True))

    def test_phase(self, tsData):
        self._scores = None
        dataset = self._dataset(tsData, "test")
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        self.model.eval()
        scores = []
        all_x = []
        with torch.no_grad():
            for x, target in progress_iter(loader, "scoring", unit="batch", total=len(loader), device=self.device):
                x, target = x.to(self.device), target.to(self.device)
                output = self.model(x, return_last=self.debug)
                scores.append(torch.sub(output, target).abs().cpu())
                if self.debug:
                    all_x.append(x.cpu())
        if self.debug:
            directory = Path(__file__).resolve().parent
            torch.save(self.model.state_dict(), directory / "model.pth")
            np.save(directory / "all_x.npy", torch.cat(all_x, dim=0)[..., -1].numpy())
        scores = torch.cat(scores, dim=0)[..., -1].numpy().flatten()
        scores[np.isnan(scores)] = 1000
        self._scores = scores

    def anomaly_score(self):
        return getattr(self, "_scores", None)
