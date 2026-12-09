"""EasyTSAD interface for the official VAN-AD model.

Complete test windows follow the upstream non-overlapping evaluation. When a
series has a trailing partial window, a final overlapping complete window is
scored and only its previously uncovered tail is retained. This extension is
needed for a score at every EasyTSAD timestamp. Inputs shorter than a window
are unsupported. The generic training split follows the upstream TAB loader;
train_fraction=0.7 reproduces the PSM loader's additional split.
"""
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import report_progress

# rec_model imports the upstream GAF utility as utils.GAF.
_UPSTREAM = Path(__file__).resolve().parent / "upstream"
if str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))
from .upstream.vanad.vanad_model import VANAD as UpstreamVANAD
from .upstream.vanad.rec_model import MAE_ARCH, MAE_DOWNLOAD_URL

_DEFAULTS = dict(arch="mae_base", finetune_type="none", seq_len=196,
    periodicity=1, image_method="multi_var", image_mask="complementary",
    denormalize=True, use_nf=True, n_blocks=5, hidden_size=64, n_hidden=1,
    cond_label_size=0, activation="tanh", batch_norm=False, lambda_nf=0.01,
    lambda_rec=1.0, batch_size=128, num_workers=4, data_ratio=1.0,
    epochs=5, lr=0.001, seed=42, train_stride=10, train_fraction=1.0)


def _array(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not len(x) or not x.shape[1]:
        raise ValueError("VANAD requires a nonempty [time, channels] array")
    if not np.isfinite(x).all():
        raise ValueError("VANAD requires finite input values")
    return x


class _Windows(Dataset):
    def __init__(self, data, length, starts):
        self.data = data
        self.length = length
        self.starts = starts

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        start = self.starts[i]
        return torch.from_numpy(self.data[start:start + self.length].copy())


def _checkpoint(arch):
    if arch not in MAE_ARCH:
        raise ValueError(f"Unknown MAE architecture: {arch}")
    directory = Path(__file__).resolve().parent / "runtime" / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    filename = MAE_ARCH[arch][1]
    target = directory / filename
    if not target.is_file():
        temporary = None
        try:
            with requests.get(MAE_DOWNLOAD_URL + filename, stream=True, timeout=(30, 300)) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=directory, prefix="mae-", suffix=".tmp", delete=False) as output:
                    temporary = Path(output.name)
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return target


class VANAD(BaseMethod):
    def __init__(self, params):
        self.params = {**_DEFAULTS, **params}
        self.args = SimpleNamespace(**self.params)
        p = self.args
        if p.seq_len < 1 or p.train_stride < 1 or p.batch_size < 1:
            raise ValueError("seq_len, train_stride and batch_size must be positive")
        if not 0 < p.data_ratio <= 1 or not 0 < p.train_fraction <= 1:
            raise ValueError("data_ratio and train_fraction must be in (0, 1]")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.scaler = None
        self.scores = None
        self.zero_shot = False

    def _initialize(self, data, zero_shot=False):
        p = self.args
        random.seed(p.seed)
        np.random.seed(p.seed)
        torch.manual_seed(p.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(p.seed)
        self.scaler = StandardScaler().fit(data)
        config = SimpleNamespace(**vars(p))
        config.num_vars = config.n_sensor = config.input_size = data.shape[1]
        config.use_nf = bool(p.use_nf and not zero_shot)
        # Prevent the upstream constructor's catch-all from swallowing load errors.
        config.load_ckpt = False
        config.ckpt_dir = str(Path(__file__).resolve().parent / "runtime" / "checkpoints")
        checkpoint = _checkpoint(config.arch)
        model = UpstreamVANAD(config)
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.vanad.vision_model.load_state_dict(state["model"], strict=True)
        except Exception as exc:
            raise RuntimeError(f"Could not strictly load pretrained MAE checkpoint {checkpoint}") from exc
        self.model = model.to(self.device)
        return self.scaler.transform(data).astype(np.float32)

    def _loader(self, data, starts):
        return DataLoader(_Windows(data, self.args.seq_len, starts),
            batch_size=self.args.batch_size, shuffle=False, drop_last=False,
            num_workers=self.args.num_workers)

    def train_valid_phase(self, tsTrain):
        p = self.args
        if not p.use_nf:
            raise ValueError("Flow training requires use_nf=true; use zero_shot for reconstruction-only scoring")
        self.zero_shot = False
        data = self._initialize(_array(tsTrain.train))
        report_progress("prepare_windows", device=self.device)
        data = data[:int(len(data) * p.data_ratio)]
        data = data[:int(len(data) * p.train_fraction)]
        starts = range(0, len(data) - p.seq_len + 1, p.train_stride)
        if not starts:
            raise ValueError("Training data contains no complete VANAD window")
        loader = self._loader(data, starts)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=p.lr)
        for epoch in range(p.epochs):
            report_progress("fit", unit="batch", completed=0, total=len(loader),
                            epoch=epoch + 1, epochs=p.epochs, device=self.device)
            self.model.train()
            for batch_index, inputs in enumerate(loader, 1):
                inputs = inputs.to(self.device)
                reconstruction, log_prob = self.model(inputs)
                loss = p.lambda_rec * torch.nn.functional.mse_loss(reconstruction, inputs) - p.lambda_nf * log_prob.mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_value_(self.model.parameters(), 1)
                optimizer.step()
                report_progress("fit", unit="batch", completed=batch_index, total=len(loader),
                                epoch=epoch + 1, epochs=p.epochs, device=self.device)
            for group in optimizer.param_groups:
                group["lr"] = p.lr * 0.5 ** epoch

    def train_valid_phase_all_in_one(self, tsTrains):
        # EasyTSAD zero-shot calls this hook before presenting target curves.
        # Upstream zero-test uses no flow training; fit the target scaler at test.
        self.zero_shot = True
        self.model = None
        self.scaler = None

    def test_phase(self, tsData):
        p = self.args
        test = _array(tsData.test)
        if len(test) < p.seq_len:
            raise ValueError("VANAD test series must contain at least one complete window")
        if self.zero_shot:
            self._initialize(_array(tsData.train), zero_shot=True)
        if self.model is None or self.scaler is None:
            raise RuntimeError("Call train_valid_phase before test_phase")
        if test.shape[1] != self.scaler.n_features_in_:
            raise ValueError("Training and test channel counts differ")
        test = self.scaler.transform(test).astype(np.float32)
        complete = len(test) // p.seq_len
        starts = list(range(0, complete * p.seq_len, p.seq_len))
        remainder = len(test) % p.seq_len
        if remainder:
            starts.append(len(test) - p.seq_len)
        pieces = []
        report_progress("score_windows", unit="batch", completed=0, total=len(self._loader(test, starts)), device=self.device)
        self.model.eval()
        with torch.no_grad():
            loader = self._loader(test, starts)
            for batch_index, inputs in enumerate(loader, 1):
                inputs = inputs.to(self.device)
                if self.zero_shot:
                    reconstruction, _ = self.model(inputs)
                    score = (reconstruction - inputs).square().mean(dim=-1)
                else:
                    reconstruction, log_prob = self.model(inputs, flag="test")
                    score = p.lambda_rec * (reconstruction - inputs).square().mean(dim=-1) - p.lambda_nf * log_prob
                pieces.append(score.cpu().numpy())
                report_progress("score_windows", unit="batch", completed=batch_index, total=len(loader), device=self.device)
        windows = np.concatenate(pieces, axis=0)
        scores = windows[:complete].reshape(-1)
        if remainder:
            scores = np.concatenate((scores, windows[-1, -remainder:]))
        self.scores = scores

    def anomaly_score(self):
        return self.scores
