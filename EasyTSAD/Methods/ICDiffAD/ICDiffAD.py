"""EasyTSAD interface to the official ICDiffAD diffusion model.

The upstream loader scores complete, non-overlapping test windows only; any
incomplete tail is omitted. Generic feature arrays are padded on the right to
meet the U-Net's four spatial downsampling stages. Padded features are excluded
from the reported reconstruction error.
"""
import random
from types import MethodType

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter
from .upstream.model.model import GaussianDiffusion
from .upstream.model.modules.unet_S4 import ResnetBlocWithAttn


def _checkpointed_block_forward(block, x, time_embedding):
    # Recompute the block during backward, retaining RNG state for dropout.
    # Inference uses the original forward directly.
    if block.training and torch.is_grad_enabled():
        return checkpoint(ResnetBlocWithAttn.forward, block, x, time_embedding,
                          use_reentrant=False, preserve_rng_state=True)
    return ResnetBlocWithAttn.forward(block, x, time_embedding)


class _Windows(Dataset):
    def __init__(self, data, window_size, stride):
        self.data = data
        self.window_size = window_size
        self.stride = stride
        # This is the official BaseLoader length, including for training.
        self.count = max(0, (len(data) - window_size) // window_size + 1)
        if self.count and (self.count - 1) * stride + window_size > len(data):
            raise ValueError("train_stride produces incomplete upstream windows")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        start = index * self.stride
        return torch.from_numpy(self.data[start:start + self.window_size]).unsqueeze(0)


class ICDiffAD(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.window_size = int(params.get("window_size", 1024))
        self.train_stride = int(params.get("train_stride", 100))
        self.batch_size = int(params.get("batch_size", 64))
        self.num_workers = int(params.get("num_workers", 8))
        self.num_epochs = int(params.get("num_epochs", 50))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.scaler = None
        self.scores = None
        self.n_features = None

    def _array(self, values):
        values = np.asarray(values)
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("ICDiffAD requires a time-by-feature multivariate array")
        if not np.isfinite(values).all():
            raise ValueError("ICDiffAD input must contain only finite values")
        return values

    def _transform(self, values):
        values = self._array(values)
        if values.shape[1] != self.n_features:
            raise ValueError("train and test feature counts must match")
        values = self.scaler.transform(values).astype(np.float32)
        multiple = 2 ** (len(self.params.get("channel_mults", [1, 2, 4, 8, 8])) - 1)
        padding = (-self.n_features) % multiple
        if padding:
            values = np.pad(values, ((0, 0), (0, padding)), mode="edge")
        return np.ascontiguousarray(values)

    def _loader(self, values, stride):
        return DataLoader(_Windows(values, self.window_size, stride),
                          batch_size=self.batch_size, shuffle=False,
                          num_workers=self.num_workers)

    def _build_model(self):
        p = self.params
        denoise = OmegaConf.create({
            "_target_": "EasyTSAD.Methods.ICDiffAD.upstream.model.modules.unet_S4.UNet",
            "in_channel": p.get("in_channel", 1),
            "out_channel": p.get("out_channel", 1),
            "inner_channel": p.get("inner_channel", 32),
            "norm_groups": p.get("norm_groups", 32),
            "channel_mults": p.get("channel_mults", [1, 2, 4, 8, 8]),
            "attn_res": p.get("attn_res", [8]),
            "res_blocks": p.get("res_blocks", 3),
            "dropout": p.get("dropout", 0.0),
            "with_noise_level_emb": p.get("with_noise_level_emb", True),
            "time_size": self.window_size,
        })
        schedule = {key: p.get(key, default) for key, default in (
            ("schedule", "SNR"), ("n_timestep", 200), ("tsnr", -10),
            ("MT", 10), ("linear_start", 0.0001), ("linear_end", 0.02),
            ("cosine_s", 0.008))}
        if self.device.type != "cuda":
            raise RuntimeError("The official ICDiffAD diffusion model requires CUDA")
        model = GaussianDiffusion(denoise=denoise, window_size=self.window_size,
                                  loss_type=p.get("loss_type", "l1"),
                                  conditional=p.get("conditional", False),
                                  schedule_opt=schedule,
                                  gauss_size=p.get("gauss_size", 35),
                                  sigma=p.get("sigma", 35.0)).to(self.device)
        for block in model.denoise_fn.modules():
            if isinstance(block, ResnetBlocWithAttn):
                block.forward = MethodType(_checkpointed_block_forward, block)
        return model

    def train_valid_phase(self, tsTrain):
        train = self._array(tsTrain.train)
        self.n_features = train.shape[1]
        scaler = self.params.get("scaler", "minmax").lower()
        if scaler == "minmax":
            self.scaler = MinMaxScaler()
        elif scaler in ("standard", "standardize"):
            self.scaler = StandardScaler()
        else:
            raise ValueError("Unsupported ICDiffAD scaler: " + scaler)
        self.scaler.fit(train)
        multiple = 2 ** (len(self.params.get("channel_mults", [1, 2, 4, 8, 8])) - 1)
        if self.window_size <= 0 or self.window_size % multiple:
            raise ValueError("window_size must be positive and divisible by the U-Net downsampling factor")
        if self.train_stride <= 0:
            raise ValueError("train_stride must be positive")
        loader = self._loader(self._transform(train), self.train_stride)
        if not len(loader.dataset):
            raise ValueError("training series is shorter than window_size")
        seed = int(self.params.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.model = self._build_model()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.params.get("learning_rate", 0.0001)))
        for epoch in range(1, self.num_epochs + 1):
            self.model.train()
            for data in progress_iter(
                loader, "fit", unit="batch", epoch=epoch, epochs=self.num_epochs
            ):
                data = data.to(self.device)
                loss = self.model(data)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.scores = None

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("train_valid_phase must be called before test_phase")
        test = self._transform(tsData.test)
        loader = self._loader(test, self.window_size)
        self.model.eval()
        scores = []
        with torch.no_grad():
            for data in progress_iter(loader, "score_windows", unit="batch"):
                data = data.to(self.device) + 1e-9
                reconstruction = self.model.sample(data)
                error = (reconstruction - data).square()[:, 0, :, :self.n_features]
                scores.append(error.mean(dim=-1).cpu().numpy().reshape(-1))
        self.scores = np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)

    def anomaly_score(self):
        return self.scores
