"""TranAD's joint-channel reconstruction and per-timepoint score."""

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ...Runtime.Progress import progress_iter
from ..multivariate import MultivariateWindows
from .model import TranADModel


class MultivariateTranAD:
    def __init__(self, params, channels, device):
        self.model = TranADModel(channels).to(device=device, dtype=torch.float64)
        self.device = device
        self.batch = params["batch_size"]
        self.window = params["window_size"]
        self.epochs = params["epochs"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=params["lr"], weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 5, 0.9)

    def fit(self, values):
        loader = DataLoader(MultivariateWindows(values, self.window, history=True), batch_size=self.batch)
        self.model.train()
        for epoch in range(1, self.epochs + 1):
            for window in progress_iter(loader, "fit", unit="batch", epoch=epoch, epochs=self.epochs):
                window = window.to(self.device, dtype=torch.float64).transpose(0, 1)
                target = window[-1:]
                self.optimizer.zero_grad()
                first, second = self.model(window, target)
                (F.mse_loss(first, target) / epoch + (1 - 1 / epoch) * F.mse_loss(second, target)).backward()
                self.optimizer.step()
            self.scheduler.step()

    @torch.no_grad()
    def score(self, values):
        loader = DataLoader(MultivariateWindows(values, self.window, history=True), batch_size=self.batch)
        self.model.eval()
        scores = []
        for window in progress_iter(loader, "score_windows", unit="batch"):
            window = window.to(self.device, dtype=torch.float64).transpose(0, 1)
            target = window[-1:]
            _, reconstructed = self.model(window, target)
            scores.append((reconstructed - target).square().mean(dim=-1)[0].cpu())
        return torch.cat(scores).numpy()
