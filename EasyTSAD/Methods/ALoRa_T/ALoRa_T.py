"""EasyTSAD adapter for the upstream multivariate ALoRa-T detector.

Validation uses EasyTSAD's validation split, rather than the upstream solver's
unlabelled test set. The first window's rank is extended over its full span.
"""
import copy
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.model.ALoRa import ALoRaT


class _Windows(Dataset):
    def __init__(self, values, size):
        self.values = np.asarray(values, dtype=np.float32)
        self.size = size
        if len(values) < size:
            raise ValueError("ALoRa_T requires at least win_size observations")

    def __len__(self):
        return len(self.values) - self.size + 1

    def __getitem__(self, index):
        return torch.from_numpy(self.values[index:index + self.size])


class ALoRa_T(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.window = int(params.get("win_size", 20))
        self.batch_size = int(params.get("batch_size", 256))
        self.epochs = int(params.get("num_epochs", 5))
        self.lr = float(params.get("lr", 1e-4))
        self.threshold = float(params.get("rank_threshold", 0.01))
        if min(self.window, self.batch_size, self.epochs) < 1:
            raise ValueError("win_size, batch_size, and num_epochs must be positive")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler = StandardScaler()
        self.model = None
        self.scores = None

    @staticmethod
    def _array(data):
        x = np.asarray(data, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] < 2:
            raise ValueError("ALoRa_T requires time-major multivariate data with at least two channels")
        return np.nan_to_num(x)

    def _loader(self, values):
        return DataLoader(_Windows(values, self.window), batch_size=self.batch_size, shuffle=False)

    def train_valid_phase(self, tsTrain):
        p = self.params
        seed = int(p.get("seed", 52))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
        train = self._array(tsTrain.train)
        valid = self._array(tsTrain.valid)
        channels = train.shape[1]
        if valid.shape[1] != channels:
            raise ValueError("Training and validation channel counts differ")
        width = min(int(p.get("d_model", 702)), int(p.get("top_k_limit", 512)), channels * (channels - 1) // 2)
        if width < int(p.get("n_heads", 8)) or width % 2:
            raise ValueError("ALoRa_T requires an even effective pair width at least as large as n_heads")
        if self.window > 5000:
            raise ValueError("ALoRa_T positional embedding supports windows of at most 5000")
        report_progress("fit standard scaler", device=self.device)
        train = self.scaler.fit_transform(train)
        report_progress("fit standard scaler complete", device=self.device)
        valid = self.scaler.transform(valid)
        train_loader, valid_loader = self._loader(train), self._loader(valid)
        self.channels = channels
        dataset = p.get("dataset")
        self.model = ALoRaT(win_size=self.window, enc_in=channels, c_out=channels,
                            d_model=int(p.get("d_model", 702)), n_heads=int(p.get("n_heads", 8)),
                            e_layers=int(p.get("e_layers", 3)), dropout=float(p.get("dropout", 0.0)),
                            dataset=dataset, precomputed_dir=str(Path(__file__).parent / "upstream" / "data_factory" / "Preprocess"),
                            top_k_limit=int(p.get("top_k_limit", 512)),
                            token_kernel_size=int(p.get("token_kernel_size", 3))).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        patience = int(p.get("patience", 3))
        best_score, counter, checkpoint = None, 0, None
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch in progress_iter(train_loader, "train", unit="batch", total=len(train_loader), device=self.device, epoch=epoch, epochs=self.epochs):
                batch = batch.to(self.device)
                optimizer.zero_grad()
                output, attention, _ = self.model(batch)
                reg = 0.0
                for layer in attention:
                    singular = torch.linalg.svd(torch.mean(layer, dim=1), full_matrices=False)[1]
                    # Upstream slices the batch axis, not the singular-value axis.
                    truncated = singular[int(p.get("tnn_rank", 1)):]
                    gamma = float(p.get("geman_gamma", 1.0))
                    reg = reg + torch.sum(truncated / (truncated + gamma))
                loss = torch.mean((output - batch) ** 2) + float(p.get("lambda_reg", 10.0)) * reg / len(attention)
                loss.backward()
                optimizer.step()
            self.model.eval()
            losses = []
            with torch.no_grad():
                for batch in progress_iter(valid_loader, "validate", unit="batch", total=len(valid_loader), device=self.device, epoch=epoch, epochs=self.epochs):
                    batch = batch.to(self.device)
                    output, _, _ = self.model(batch)
                    losses.append(torch.mean((output - batch) ** 2).item())
            score = -float(np.mean(losses))
            # Preserve the source's nonstandard counter/reset and checkpoint logic.
            if best_score is None:
                best_score = score
                checkpoint = copy.deepcopy(self.model.state_dict())
            elif score < best_score:
                counter += 1
            if counter >= patience:
                break
            best_score = score
            checkpoint = copy.deepcopy(self.model.state_dict())
            counter = 0
            for group in optimizer.param_groups:
                group["lr"] = self.lr * (0.5 ** (epoch - 1))
        self.model.load_state_dict(checkpoint)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("ALoRa_T must be trained before scoring")
        self.scores = None
        values = self._array(tsData.test)
        if values.shape[1] != self.channels:
            raise ValueError("Training and test channel counts differ")
        report_progress("transform test data", device=self.device)
        values = self.scaler.transform(values)
        report_progress("transform test data complete", device=self.device)
        loader = self._loader(values)
        self.model.eval()
        ranks, errors = [], []
        with torch.no_grad():
            for batch in progress_iter(loader, "score", unit="batch", total=len(loader), device=self.device):
                batch = batch.to(self.device)
                output, attention, _ = self.model(batch)
                singular = torch.linalg.svd(attention[-1].mean(dim=1), full_matrices=False)[1]
                ranks.append((singular > self.threshold).sum(dim=1).cpu().numpy())
                mse = ((output - batch) ** 2).mean(dim=-1)
                if not errors:
                    errors.append(mse[0].cpu().numpy())
                    errors.append(mse[1:, -1].cpu().numpy())
                else:
                    errors.append(mse[:, -1].cpu().numpy())
        ranks = np.concatenate(ranks)
        aligned = np.concatenate((np.repeat(ranks[0], self.window - 1), ranks))
        self.scores = np.concatenate(errors) * aligned

    def anomaly_score(self):
        if self.scores is None:
            raise RuntimeError("ALoRa_T has not scored test data")
        return self.scores
