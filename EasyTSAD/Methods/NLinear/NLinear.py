"""EasyTSAD adapter for TAB's NLinear reconstruction detector."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


# Load the official network directly, avoiding TAB's eager imports of unrelated models.
_path = Path(__file__).parent / "upstream/ts_benchmark/baselines/time_series_library/patchs/NLinear.py"
_spec = importlib.util.spec_from_file_location("_tab_nlinear_network", _path)
_network = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_network)


class _Windows(Dataset):
    def __init__(self, values, width, stride):
        self.values = np.asarray(values, dtype=np.float32)
        self.width = width
        self.stride = stride

    def __len__(self):
        return max(0, (len(self.values) - self.width) // self.stride + 1)

    def __getitem__(self, index):
        start = index * self.stride
        return torch.from_numpy(self.values[start:start + self.width])


def _matrix(values):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("NLinear expects a time-by-channel numeric array")
    return values


class NLinear(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.width = int(params.get("seq_len", 100))
        self.batch_size = int(params.get("batch_size", 128))
        self.epochs = int(params.get("num_epochs", 3))
        self.lr = float(params.get("lr", 0.0001))
        self.patience = int(params.get("patience", 3))
        self.lradj = params.get("lradj", "type1")
        self.individual = bool(params.get("individual", False))
        self.seed = int(params.get("seed", 2021))
        if self.width < 1 or self.batch_size < 1 or self.epochs < 1 or self.patience < 1:
            raise ValueError("seq_len, batch_size, num_epochs and patience must be positive")
        if int(params.get("horizon", 0)) != 0:
            raise ValueError("NLinear anomaly reconstruction requires horizon=0")
        if self.lradj not in ("type1", "type2"):
            raise ValueError("NLinear supports lradj type1 or type2")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler = StandardScaler()
        self.model = None
        self._score = None

    def train_valid_phase(self, tsTrain):
        self.model = None
        self._score = None
        values = _matrix(tsTrain.train)
        border = int(len(values) * 0.8)
        if min(border, len(values) - border) < self.width:
            # Keep the ordinary TAB split whenever it yields two full windows.
            # EasyTSAD often aliases valid to train, so never append that alias.
            if len(values) < 2 * self.width:
                supplied = getattr(tsTrain, "valid", None)
                if supplied is not None:
                    supplied = _matrix(supplied)
                    if (supplied.shape[1] == values.shape[1]
                            and not np.shares_memory(values, supplied)
                            and not np.array_equal(values, supplied)):
                        border = len(values)
                        values = np.concatenate((values, supplied), axis=0)
            if len(values) < 2 * self.width:
                raise ValueError("NLinear requires at least two disjoint seq_len windows in training and validation data")
            border = min(max(border, self.width), len(values) - self.width)
        report_progress("fit: standard scaler")
        train = self.scaler.fit_transform(values[:border])
        valid = self.scaler.transform(values[border:])
        torch.manual_seed(self.seed)
        config = SimpleNamespace(task_name="anomaly_detection", seq_len=self.width, enc_in=values.shape[1])
        self.model = _network.NLinear(config, individual=self.individual).to(self.device)
        self.channels = values.shape[1]
        train_loader = DataLoader(_Windows(train, self.width, 1), batch_size=self.batch_size, shuffle=True)
        valid_loader = DataLoader(_Windows(valid, self.width, 1), batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        best_loss = None
        best_state = None
        stale = 0
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch in progress_iter(train_loader, "fit", unit="batch", device=self.device, epoch=epoch, epochs=self.epochs):
                batch = batch.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(batch, None, None, None), batch)
                loss.backward()
                optimizer.step()
            self.model.eval()
            losses = []
            with torch.no_grad():
                for batch in progress_iter(valid_loader, "validate", unit="batch", device=self.device, epoch=epoch, epochs=self.epochs):
                    batch = batch.to(self.device)
                    losses.append(criterion(self.model(batch, None, None, None), batch).item())
            valid_loss = np.mean(losses)
            if best_loss is None or valid_loss <= best_loss:
                best_loss = valid_loss
                best_state = copy.deepcopy(self.model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
            if self.lradj == "type1":
                lr = self.lr * (0.5 ** (epoch - 1))
            else:
                lr = {2: 5e-5, 4: 1e-5, 6: 1e-6, 8: 1e-6, 10: 5e-7, 15: 1e-7, 20: 5e-8}.get(epoch)
            if lr is not None:
                for group in optimizer.param_groups:
                    group["lr"] = lr
        self.model.load_state_dict(best_state)

    def test_phase(self, tsData):
        self._score = None
        if self.model is None:
            raise ValueError("NLinear must be trained before scoring")
        values = _matrix(tsData.test)
        if values.shape[1] != self.channels:
            raise ValueError("NLinear test channel count differs from training")
        if len(values) < self.width:
            raise ValueError("NLinear requires at least seq_len test points")
        report_progress("score: standard scaler")
        values = self.scaler.transform(values)
        loader = DataLoader(_Windows(values, self.width, self.width), batch_size=self.batch_size, shuffle=False)
        self.model.eval()
        scores = []
        with torch.no_grad():
            for batch in progress_iter(loader, "score", unit="batch", device=self.device):
                batch = batch.to(self.device)
                scores.append(((self.model(batch, None, None, None) - batch) ** 2).mean(dim=-1).cpu().numpy().reshape(-1))
            remainder = len(values) % self.width
            if remainder:
                report_progress("score: anchored tail", unit="window", completed=0, total=1, device=self.device)
                tail = torch.from_numpy(np.asarray(values[-self.width:], dtype=np.float32)).unsqueeze(0).to(self.device)
                tail_score = ((self.model(tail, None, None, None) - tail) ** 2).mean(dim=-1).cpu().numpy().reshape(-1)
                scores.append(tail_score[-remainder:])
                report_progress("score: anchored tail", unit="window", completed=1, total=1, device=self.device)
        self._score = np.concatenate(scores)

    def anomaly_score(self):
        return self._score
