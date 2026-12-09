"""EasyTSAD adapter for the released COCA network and training objective."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from merlion.transform.normalize import MeanVarNormalize
from merlion.utils import TimeSeries

from .. import BaseMethod
from ...Runtime.Progress import progress_iter
from .upstream.models.COCA.coca_network.model import base_Model


class COCA(BaseMethod):
    def __init__(self, params):
        self.cfg = SimpleNamespace(**params)
        requested = params.get("device", "auto")
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(requested)
        self.model = None
        self.scores = None

    @staticmethod
    def _series(values, channels=None):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("COCA requires a nonempty finite time-by-channel series")
        if channels is not None and x.shape[1] != channels:
            raise ValueError("COCA channel count differs from the training series")
        return x

    def _windows(self, x, pad=False):
        w, step = self.cfg.window_size, self.cfg.time_step
        if pad and len(x) < w:
            x = np.pad(x, ((0, w - len(x)), (0, 0)), mode="edge")
        if len(x) < w:
            return np.empty((0, x.shape[1], w), dtype=np.float64)
        return np.stack([x[i:i+w].T for i in range(0, len(x)-w+1, step)])

    def _loader(self, windows, training=False):
        x = torch.from_numpy(windows)
        if training:
            # The released augmentation draws one factor per window and time position,
            # shared across channels, and precomputes both views once.
            factor = np.random.normal(2., self.cfg.scale_ratio, (len(x), x.shape[2]))
            scale = windows * factor[:, None, :]
            jitter = windows + np.random.normal(0., self.cfg.jitter_ratio, windows.shape)
            dataset = TensorDataset(x, torch.from_numpy(scale), torch.from_numpy(jitter))
        else:
            dataset = TensorDataset(x)
        return DataLoader(dataset, batch_size=self.cfg.batch_size, shuffle=training,
                          drop_last=self.cfg.drop_last if training else False, num_workers=0)

    def _center(self, loader, center, epoch):
        self.model.eval()
        count = 0
        with torch.no_grad():
            for x, a, b in progress_iter(loader, "center", unit="batch", total=len(loader),
                                         device=self.device, epoch=epoch, epochs=self.cfg.num_epoch):
                inputs = torch.cat((x, a, b)).float().to(self.device)
                out, rec = self.model(inputs)
                count += len(out)
                center += torch.cat((out, rec)).sum(dim=0)
        center /= 2 * count
        eps = self.cfg.center_eps
        center[(center.abs() < eps) & (center < 0)] = -eps
        center[(center.abs() < eps) & (center > 0)] = eps
        return center

    def _loss(self, output, reconstruction, center, radius):
        output = F.normalize(output, dim=1)
        reconstruction = F.normalize(reconstruction, dim=1)
        center = F.normalize(center.unsqueeze(0), dim=1)
        score = (1 - F.cosine_similarity(output, center, eps=1e-6)
                 + 1 - F.cosine_similarity(reconstruction, center, eps=1e-6))
        sigma1 = torch.sqrt(output.var(dim=0) + 0.0001)
        sigma2 = torch.sqrt(reconstruction.var(dim=0) + 0.0001)
        regularizer = ((1 - sigma1).clamp_min(0) + (1 - sigma2).clamp_min(0)).mean() / 2
        if self.cfg.objective == "soft-boundary":
            oc = radius + (score - radius).clamp_min(0).mean() / self.cfg.nu
        else:
            oc = score.mean()
        return self.cfg.omega1 * oc + self.cfg.omega2 * regularizer, score

    def train_valid_phase(self, tsTrain):
        cfg = self.cfg
        if cfg.window_size < 1 or not 0 < cfg.time_step <= cfg.window_size:
            raise ValueError("COCA requires 0 < time_step <= window_size")
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        train = self._series(tsTrain.train)
        valid = self._series(tsTrain.valid, train.shape[1])
        self.channels = train.shape[1]
        normalizer = MeanVarNormalize()
        normalizer.train(TimeSeries.from_pd(pd.DataFrame(train)))
        self.bias, self.scale = np.asarray(normalizer.bias), np.asarray(normalizer.scale)
        train_windows = self._windows((train - self.bias) / self.scale)
        if np.array_equal(train, valid):
            split = len(train_windows) - int(np.ceil(len(train_windows) * 0.2))
            train_windows, valid_windows = train_windows[:split], train_windows[split:]
        else:
            valid_windows = self._windows((valid - self.bias) / self.scale)
        if not len(train_windows) or not len(valid_windows):
            raise ValueError("COCA needs at least one complete training and validation window")
        train_loader = self._loader(train_windows, training=True)
        valid_loader = self._loader(valid_windows)
        if not len(train_loader):
            raise ValueError("COCA training loader is empty; reduce batch_size or disable drop_last")
        cfg.input_channels = self.channels
        self.model = base_Model(cfg, self.device).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')
        center = self._center(train_loader, torch.zeros(cfg.project_channels, device=self.device), 0)
        radius = torch.tensor(0., device=self.device)
        for epoch in range(1, cfg.num_epoch + 1):
            self.model.train()
            losses = []
            for x, a, b in progress_iter(train_loader, "fit", unit="batch", total=len(train_loader),
                                         device=self.device, epoch=epoch, epochs=cfg.num_epoch):
                optimizer.zero_grad()
                out, rec = self.model(torch.cat((x, a, b)).float().to(self.device))
                loss, score = self._loss(out, rec, center, radius)
                if cfg.objective == 'soft-boundary' and epoch >= cfg.freeze_length_epoch:
                    radius = torch.tensor(np.quantile(score.detach().cpu().numpy(), 1 - cfg.nu), device=self.device)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            self.model.eval()
            with torch.no_grad():
                for (x,) in progress_iter(valid_loader, "validate", unit="batch", total=len(valid_loader),
                                          device=self.device, epoch=epoch, epochs=cfg.num_epoch):
                    self.model(x.float().to(self.device))
            if epoch < cfg.change_center_epoch:
                center = self._center(train_loader, center, epoch)
            scheduler.step(float(np.mean(losses)))
        self.center = center

    def test_phase(self, tsData):
        if self.model is None or not hasattr(self, 'center'):
            raise RuntimeError("COCA must be trained before scoring")
        x = self._series(tsData.test, self.channels)
        windows = self._windows((x - self.bias) / self.scale, pad=True)
        loader = self._loader(windows)
        scores = []
        self.model.eval()
        with torch.no_grad():
            for (batch,) in progress_iter(loader, "score", unit="batch", total=len(loader), device=self.device):
                out, rec = self.model(batch.float().to(self.device))
                center = F.normalize(self.center.unsqueeze(0), dim=1)
                score = (1 - F.cosine_similarity(F.normalize(out, dim=1), center, eps=1e-6)
                         + 1 - F.cosine_similarity(F.normalize(rec, dim=1), center, eps=1e-6))
                scores.extend(score.cpu().numpy())
        scores = np.repeat(np.asarray(scores), self.cfg.time_step)
        self.scores = np.pad(scores, (0, max(0, len(x) - len(scores))), mode='edge')[:len(x)]
        if not np.isfinite(self.scores).all():
            raise ValueError("COCA produced nonfinite anomaly scores")

    def anomaly_score(self):
        return self.scores
