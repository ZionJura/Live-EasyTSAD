"""EasyTSAD adapter for the official CAD forecasting model."""

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping

from EasyTSAD.Methods import BaseMethod
from EasyTSAD.Runtime.Progress import report_progress


_DEFAULTS = dict(window=16, horize=1, batch_size=128, num_experts=5,
                 n_kernel=16, experts_out=128, experts_hidden=256,
                 towers_hidden=32, criterion="l2", exp_dropout=0.2,
                 tow_dropout=0.1, conv_dropout=0.1, sg_ratio=0.7,
                 lr=0.001, max_epochs=10, patience=5, seed=2023, stride=1,
                 preprocessing="train_minmax")


def _array(data):
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError("CAD expects a time-major array with at least one channel")
    if not np.isfinite(data).all():
        raise ValueError("CAD requires finite numeric observations")
    return np.ascontiguousarray(data)


class _Windows(Dataset):
    def __init__(self, data, window, horizon):
        self.data = torch.from_numpy(data)
        self.window = window
        self.horizon = horizon
        self.count = max(len(data) - window - horizon + 1, 0)
        if not self.count:
            raise ValueError(f"CAD needs at least {window + horizon} observations; got {len(data)}")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        end = index + self.window
        return self.data[index:end], self.data[end + self.horizon - 1].unsqueeze(0)


class _Expert(nn.Module):
    def __init__(self, hp):
        super().__init__()
        self.conv = nn.Conv2d(1, hp.n_kernel, (hp.window, 1))
        self.dropout = nn.Dropout(hp.exp_dropout)
        self.fc1 = nn.Linear(hp.n_kernel * hp.n_multiv, hp.experts_hidden)
        self.fc2 = nn.Linear(hp.experts_hidden, hp.experts_out)

    def forward(self, x):
        x = self.dropout(F.relu(self.conv(x.unsqueeze(1).contiguous())))
        x = torch.flatten(x, start_dim=1).contiguous()
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


class _Tower(nn.Module):
    def __init__(self, hp):
        super().__init__()
        self.fc1 = nn.Linear(hp.experts_out, hp.towers_hidden)
        self.fc2 = nn.Linear(hp.towers_hidden, 1)
        self.dropout = nn.Dropout(hp.tow_dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


class _MMoE(pl.LightningModule):
    def __init__(self, hp):
        super().__init__()
        self.hp = hp
        self.experts = nn.ModuleList([_Expert(hp) for _ in range(hp.num_experts)])
        self.w_gates = nn.ParameterList([nn.Parameter(torch.randn(hp.window, hp.num_experts))
                                         for _ in range(hp.n_multiv)])
        self.share_gate = nn.Parameter(torch.randn(hp.window, hp.num_experts))
        self.towers = nn.ModuleList([_Tower(hp) for _ in range(hp.n_multiv)])
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        experts = torch.stack([expert(x) for expert in self.experts])
        gates = [self.softmax((x[:, :, i] @ self.w_gates[i]) * (1 - self.hp.sg_ratio)
                              + (x[:, :, i] @ self.share_gate) * self.hp.sg_ratio)
                 for i in range(self.hp.n_multiv)]
        tower_inputs = [(gate.t().unsqueeze(2).expand(-1, -1, self.hp.experts_out)
                         * experts).sum(dim=0) for gate in gates]
        return torch.stack([tower(value) for tower, value in zip(self.towers, tower_inputs)],
                           dim=0).permute(1, 2, 0)

    def _loss(self, x, y):
        prediction = self(x)
        return F.l1_loss(prediction, y) if self.hp.criterion == "l1" else F.mse_loss(prediction, y)

    def training_step(self, batch, batch_idx):
        return self._loss(*batch)

    def validation_step(self, batch, batch_idx):
        loss = self._loss(*batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hp.lr)
        return [optimizer], [torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)]


class _Progress(pl.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        completed = trainer.current_epoch + 1
        report_progress("training", unit="epoch", completed=completed,
                        total=trainer.max_epochs, device=pl_module.device,
                        epoch=completed, epochs=trainer.max_epochs)


class CAD(BaseMethod):
    def __init__(self, params=None):
        super().__init__()
        config = dict(_DEFAULTS)
        if params:
            config.update(params)
        self.hp = SimpleNamespace(**config)
        if self.hp.window < 1 or self.hp.horize < 1 or self.hp.batch_size < 1:
            raise ValueError("window, horize and batch_size must be positive")
        if self.hp.stride != 1:
            raise ValueError("CAD uses stride 1")
        if self.hp.criterion not in ("l1", "l2"):
            raise ValueError("criterion must be l1 or l2")
        if self.hp.preprocessing not in ("prepared", "train_minmax"):
            raise ValueError("preprocessing must be prepared or train_minmax")
        self.model = None
        self._score = None
        self.device = torch.device("cuda" if pl.accelerators.CUDAAccelerator.is_available() else "cpu")
        self._min = self._scale = None

    def train_valid_phase(self, tsTrain):
        data = _array(tsTrain.train)
        if self.hp.preprocessing == "train_minmax":
            if not len(data):
                raise ValueError("CAD requires a nonempty training series")
            self._min = data.min(axis=0)
            span = data.max(axis=0) - self._min
            self._scale = np.where(span == 0, 1.0, span)
            data = np.ascontiguousarray(np.clip((data - self._min) / self._scale, -1, 3))
        self.hp.n_multiv = data.shape[1]
        windows = _Windows(data, self.hp.window, self.hp.horize)
        torch.manual_seed(self.hp.seed)
        torch.cuda.manual_seed(self.hp.seed)
        np.random.seed(self.hp.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.model = _MMoE(self.hp)
        self._score = None
        train_loader = DataLoader(windows, batch_size=self.hp.batch_size, shuffle=True)
        valid_loader = DataLoader(windows, batch_size=self.hp.batch_size, shuffle=True)
        trainer = pl.Trainer(max_epochs=self.hp.max_epochs,
                             callbacks=[EarlyStopping(monitor="val_loss", patience=self.hp.patience, mode="min"), _Progress()],
                             logger=False, enable_checkpointing=False,
                             accelerator="cuda" if self.device.type == "cuda" else "cpu", devices=1)
        trainer.fit(self.model, train_dataloaders=train_loader, val_dataloaders=valid_loader)
        self.model.to(self.device)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("CAD must be trained before scoring")
        data = _array(tsData.test)
        if data.shape[1] != self.hp.n_multiv:
            raise ValueError("CAD train and test channel counts must match")
        if self.hp.preprocessing == "train_minmax":
            data = np.ascontiguousarray(np.clip((data - self._min) / self._scale, -1, 3))
        windows = _Windows(data, self.hp.window, self.hp.horize)
        loader = DataLoader(windows, batch_size=self.hp.batch_size, shuffle=False)
        scores = []
        self.model.eval()
        with torch.no_grad():
            for index, (x, y) in enumerate(loader, 1):
                error = (y.to(self.device) - self.model(x.to(self.device))).abs()
                if self.hp.criterion == "l2":
                    error = error.square()
                scores.append(error.mean(dim=(1, 2)).cpu().numpy())
                report_progress("inference", unit="batch", completed=index,
                                total=len(loader), device=self.device)
        self._score = np.concatenate(scores)

    def anomaly_score(self):
        return self._score
