"""EasyTSAD adapter for the official SDFVAE implementation."""
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.sdfvae.model import SDFVAE as OfficialSDFVAE


_SUPPORTED_CHANNELS = (16, 24, 38, 48)


class _WindowDataset(Dataset):
    """Lazily materialize SDFVAE windows so long MTS series stay bounded in memory."""
    def __init__(self, sequence, endpoints, T, w, stride, history_length, left_pad=False):
        self.sequence = np.asarray(sequence, dtype=np.float32)
        self.endpoints = np.asarray(endpoints, dtype=np.int64)
        self.T, self.w, self.stride = T, w, stride
        self.history_length, self.left_pad = history_length, left_pad

    def __len__(self):
        return len(self.endpoints)

    def __getitem__(self, index):
        end = int(self.endpoints[index])
        start = end - self.history_length + 1
        if start < 0:
            if not self.left_pad:
                raise ValueError("A complete SDFVAE window is unavailable")
            context = self.sequence[np.maximum(np.arange(start, end + 1), 0)]
        else:
            context = self.sequence[start:end + 1]
        if len(context) < self.history_length:
            context = np.concatenate(
                [np.repeat(context[:1], self.history_length - len(context), axis=0), context], axis=0
            )
        sample = np.empty((self.T, 1, self.sequence.shape[1], self.w), dtype=np.float32)
        for k in range(self.T):
            offset = k * self.stride
            sample[k, 0] = context[offset:offset + self.w].T
        return (torch.from_numpy(sample),)


class SDFVAE(BaseMethod):
    """Static and dynamic factorized VAE for multivariate KPI anomalies."""
    def __init__(self, params: dict) -> None:
        super().__init__()
        self.params = params
        requested = params.get("device", "cpu")
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(requested)
        self.T = int(params.get("T", 20)); self.w = int(params.get("win_size", 36))
        self.l = int(params.get("l", 10)); self.batch_size = int(params.get("batch_size", 64))
        self.test_batch_size = int(params.get("test_batch_size", 1)); self.epochs = int(params.get("epochs", 50))
        self.model = None; self._scores = None; self._scaler = None
        if self.T < 2: raise ValueError("SDFVAE requires T >= 2")
        if self.l < 1 or self.w < 1: raise ValueError("l and win_size must be positive")

    @property
    def history_length(self):
        return self.w + (self.T - 1) * self.l

    def _array(self, values, name):
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"SDFVAE requires {name} with shape [time, channels]")
        if len(array) == 0 or not np.isfinite(array).all():
            raise ValueError(f"SDFVAE received empty or nonfinite {name}")
        return array

    def _fit_scale(self, train):
        self._scaler = MinMaxScaler(feature_range=(-1.0, 1.0)).fit(train)
        return self._scaler.transform(train)

    def _scale(self, values):
        scaled = self._scaler.transform(values)
        if not np.isfinite(scaled).all():
            raise ValueError("SDFVAE scaling produced nonfinite values")
        return scaled

    def _loader(self, sequence, endpoints, batch_size, shuffle, left_pad=False):
        dataset = _WindowDataset(sequence, endpoints, self.T, self.w, self.l,
                                 self.history_length, left_pad=left_pad)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                          drop_last=False, num_workers=0)

    def _new_model(self, n):
        p = self.params
        return OfficialSDFVAE(
            s_dim=int(p.get("s_dims", 8)), d_dim=int(p.get("d_dims", 10)),
            conv_dim=int(p.get("conv_dims", 100)), hidden_dim=int(p.get("hidden_dims", 40)),
            T=self.T, w=self.w, n=n, enc_dec=p.get("enc_dec", "CNN"),
            device=self.device,
        ).to(self.device)

    @staticmethod
    def _loss(data, output):
        (s_mean, s_logvar, _s, d_post_mean, d_post_logvar, _d,
         d_prior_mean, d_prior_logvar, recon_mu, recon_logsigma) = output
        batch = data.size(0)
        loglikelihood = -0.5 * torch.sum(
            ((data - recon_mu) / torch.exp(recon_logsigma)) ** 2
            + 2 * recon_logsigma + np.log(2 * np.pi)
        )
        kld_s = -0.5 * torch.sum(1 + s_logvar - s_mean ** 2 - torch.exp(s_logvar))
        post_var = torch.exp(d_post_logvar)
        prior_var = torch.exp(d_prior_logvar)
        kld_d = 0.5 * torch.sum(
            d_prior_logvar - d_post_logvar
            + (post_var + (d_post_mean - d_prior_mean) ** 2) / prior_var - 1
        )
        return (-loglikelihood + kld_s + kld_d) / batch

    def train_valid_phase(self, tsTrain):
        train = self._array(tsTrain.train, "training data")
        valid = self._array(tsTrain.valid, "validation data")
        n = train.shape[1]
        if n not in _SUPPORTED_CHANNELS:
            raise ValueError(
                "SDFVAE official CNN supports only 16, 24, 38, or 48 channels; "
                f"received {n}"
            )
        if valid.shape[1] != n:
            raise ValueError("Training and validation channel counts must match")
        train_scaled = self._fit_scale(train)
        valid_scaled = self._scale(valid)
        train_endpoints = np.arange(self.history_length - 1, len(train), dtype=np.int64)
        if len(train_endpoints) == 0:
            raise ValueError("Training series is shorter than the SDFVAE history length")
        validation_source = np.concatenate([train_scaled, valid_scaled], axis=0)
        valid_endpoints = np.arange(len(train), len(validation_source), dtype=np.int64)
        train_loader = self._loader(train_scaled, train_endpoints, self.batch_size, True)
        valid_loader = self._loader(validation_source, valid_endpoints, self.batch_size, False, True)
        self.model = self._new_model(n)
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=float(self.params.get("learning_rate", 0.0002))
        )
        self._scores = None
        report_progress("fit", unit="epoch", completed=0, total=self.epochs, device=self.device)
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for (batch,) in progress_iter(
                train_loader, "fit", unit="batch", total=len(train_loader),
                device=self.device, epoch=epoch, epochs=self.epochs
            ):
                batch = batch.to(self.device)
                optimizer.zero_grad()
                loss = self._loss(batch, self.model(batch))
                loss.backward()
                optimizer.step()
            self.model.eval()
            for (batch,) in progress_iter(
                valid_loader, "validate", unit="batch", total=len(valid_loader),
                device=self.device, epoch=epoch, epochs=self.epochs
            ):
                with torch.no_grad():
                    self._loss(batch.to(self.device), self.model(batch.to(self.device)))
            report_progress(
                "fit", unit="epoch", completed=epoch, total=self.epochs,
                device=self.device, epoch=epoch, epochs=self.epochs
            )

    def test_phase(self, tsData):
        if self.model is None or self._scaler is None:
            raise RuntimeError("SDFVAE must be trained before scoring")
        test = self._array(tsData.test, "test data")
        train = self._array(tsData.train, "training data")
        valid = self._array(tsData.valid, "validation data")
        if train.shape[1] not in _SUPPORTED_CHANNELS:
            raise ValueError("SDFVAE received unsupported training channel count")
        if train.shape[1] != test.shape[1] or valid.shape[1] != test.shape[1]:
            raise ValueError("Training, validation, and test channel counts must match")
        history = np.concatenate([self._scale(train), self._scale(valid), self._scale(test)], axis=0)
        endpoints = np.arange(len(history) - len(test), len(history), dtype=np.int64)
        loader = self._loader(history, endpoints, self.test_batch_size, False, True)
        scores = []
        self.model.eval()
        report_progress("score", unit="batch", completed=0, total=len(loader), device=self.device)
        with torch.no_grad():
            for (batch,) in progress_iter(
                loader, "score", unit="batch", total=len(loader), device=self.device
            ):
                batch = batch.to(self.device)
                output = self.model(batch)
                x = batch[:, -1, 0, :, -1]
                mu = output[-2][:, -1, 0, :, -1]
                logsigma = output[-1][:, -1, 0, :, -1]
                score = 0.5 * torch.sum(
                    ((x - mu) / torch.exp(logsigma)) ** 2
                    + 2 * logsigma + np.log(2 * np.pi), dim=1
                )
                scores.extend(score.detach().cpu().numpy().tolist())
        self._scores = np.asarray(scores, dtype=np.float64)
        if len(self._scores) != len(test) or not np.isfinite(self._scores).all():
            raise ValueError("SDFVAE produced an invalid test score array")
        report_progress(
            "score", unit="timestamp", completed=len(self._scores),
            total=len(self._scores), device=self.device
        )

    def anomaly_score(self):
        if self._scores is None:
            raise RuntimeError("SDFVAE has not produced anomaly scores")
        return self._scores
