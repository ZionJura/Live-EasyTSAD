"""EasyTSAD adapter for the released TS2Vec + PAI scoring pipeline."""
from pathlib import Path
import importlib.util
import sys
import types

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _load_ts2vec():
    # The vendored project uses top-level names `models` and `utils`, which can
    # collide with other methods. Load those imports under a private package.
    name = "_easytsad_pai_ts2vec"
    if name + ".ts2vec" in sys.modules:
        return sys.modules[name + ".ts2vec"].TS2Vec
    root = Path(__file__).resolve().parent / "upstream" / "third_party" / "ts2vec"
    package = types.ModuleType(name)
    package.__path__ = [str(root)]
    sys.modules[name] = package
    source = (root / "ts2vec.py").read_text(encoding="utf-8")
    source = source.replace("from models import TSEncoder", "from .models import TSEncoder")
    source = source.replace("from models.losses import", "from .models.losses import")
    source = source.replace("from utils import", "from .utils import")
    module = types.ModuleType(name + ".ts2vec")
    module.__file__ = str(root / "ts2vec.py")
    module.__package__ = name
    sys.modules[module.__name__] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    except Exception:
        sys.modules.pop(module.__name__, None)
        raise
    return module.TS2Vec


def _series(data, name):
    x = np.asarray(data, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1:
        raise ValueError(f"PAI requires a univariate {name} series")
    if not np.isfinite(x).all():
        raise ValueError(f"PAI requires finite {name} values")
    return x


class PAI(BaseMethod):
    def __init__(self, params):
        self.p = params
        if params.get("backbone", "TS2Vec") != "TS2Vec" or int(params.get("input_dims", 1)) != 1:
            raise ValueError("PAI supports the univariate TS2Vec backbone")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.score = None

    def train_valid_phase(self, tsTrain):
        p = self.p
        self.score = None
        self.train = _series(tsTrain.train, "training")
        if len(self.train) < 2 ** (int(p.get("temporal_unit", 0)) + 1):
            raise ValueError("Training series is too short for TS2Vec contrastive crops")
        self.mu = float(self.train.mean())
        self.sigma = float(self.train.std() + 1e-6)
        self.train_norm = ((self.train - self.mu) / self.sigma).astype(np.float32)
        n_iters = int(p.get("n_iters", 200))
        if n_iters < 1:
            raise ValueError("n_iters must be positive")

        def iteration(model, loss):
            report_progress("fit_ts2vec", unit="iteration", completed=model.n_iters,
                            total=n_iters, device=self.device)

        model_class = _load_ts2vec()
        self.model = model_class(input_dims=1, output_dims=int(p.get("output_dims", 320)),
            hidden_dims=int(p.get("hidden_dims", 64)), depth=int(p.get("depth", 10)),
            device=self.device, lr=float(p.get("learning_rate", 0.001)),
            batch_size=int(p.get("batch_size", 8)),
            max_train_length=int(p.get("max_train_length", 3000)),
            temporal_unit=int(p.get("temporal_unit", 0)), after_iter_callback=iteration)
        report_progress("fit_ts2vec", unit="iteration", completed=0, total=n_iters, device=self.device)
        self.model.fit(self.train_norm.reshape(1, -1, 1), n_iters=n_iters, verbose=False)
        report_progress("fit_ts2vec_complete", device=self.device)

    def _distances(self, query, bank, stage):
        p = self.p
        q = torch.as_tensor(query, dtype=torch.float32)
        b = torch.as_tensor(bank, dtype=torch.float32, device=self.device)
        k = max(1, min(int(p.get("top_k", 3)), len(b)))
        batch = max(1, int(p.get("score_batch_size", 512)))
        out = []
        for start in progress_iter(range(0, len(q), batch), stage, unit="batch", device=self.device):
            d = torch.cdist(q[start:start + batch].to(self.device), b, p=2)
            out.append(d.topk(k=k, dim=1, largest=False).values.mean(dim=1).cpu())
        return torch.cat(out).numpy().astype(np.float32, copy=False)

    def _amplitudes(self, x):
        med = float(np.median(self.train))
        mad = float(np.median(np.abs(self.train - med)) + float(self.p.get("amplitude_epsilon", 1e-12)))
        mag = (np.abs(x - med) / mad).astype(np.float32)
        radius = int(self.p.get("amplitude_radius", 32))
        cs = np.concatenate(([0.0], np.cumsum(x)))
        indices = np.arange(len(x))
        left = np.maximum(0, indices - radius)
        right = np.minimum(len(x), indices + radius + 1)
        t2 = (np.abs((cs[right] - cs[left]) / (right - left) - med) / mad).astype(np.float32)
        return mag, t2

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("PAI must be trained before scoring")
        self.score = None
        p = self.p
        test = _series(tsData.test, "test")
        if len(test) == 0:
            self.score = np.empty(0, dtype=np.float32)
            return
        norm = ((test - self.mu) / self.sigma).astype(np.float32)
        full = np.concatenate((self.train_norm, norm)).reshape(1, -1, 1)
        report_progress("encode_start", device=self.device)
        representations = self.model.encode(full, causal=bool(p.get("encode_causal", True)),
            sliding_length=int(p.get("encode_sliding_length", 1)),
            sliding_padding=int(p.get("encode_sliding_padding", 200)),
            batch_size=int(p.get("encode_batch_size", 256)))[0]
        report_progress("encode_complete", device=self.device)
        train_repr = representations[:len(self.train)].astype(np.float32)
        test_repr = representations[len(self.train):].astype(np.float32)
        n = len(train_repr)
        if n <= 1:
            bank = train_repr
        else:
            k = max(min(int(p.get("bank_min_cores", 500)), max(1, n - 1)),
                    min(int(round(float(p.get("bank_fraction", 0.1)) * n)), n - 1))
            km = MiniBatchKMeans(n_clusters=k, init="k-means++", random_state=int(p.get("bank_seed", 2024)),
                batch_size=max(int(p.get("bank_kmeans_batch_min", 8192)), k),
                max_iter=int(p.get("bank_kmeans_max_iter", 50)),
                n_init=int(p.get("bank_kmeans_n_init", 1)),
                reassignment_ratio=float(p.get("bank_kmeans_reassignment_ratio", 0.01)))
            report_progress("fit_bank_start")
            km.fit(train_repr)
            report_progress("fit_bank_complete")
            bank = km.cluster_centers_
        eu_test = self._distances(test_repr, bank, "score_test_distances")
        eu_train = self._distances(train_repr, bank, "score_train_distances")
        mag_train, t2_train = self._amplitudes(self.train)
        mag_test, t2_test = self._amplitudes(test)
        eps = float(p.get("score_epsilon", 1e-9))
        def z(test_part, train_part):
            return (test_part.astype(np.float64) - float(np.mean(train_part))) / float(np.std(train_part) + eps)
        score = (float(p.get("base_weight", 0.6)) * z(eu_test, eu_train)
                 + float(p.get("magnitude_weight", 0.4)) * z(mag_test, mag_train)
                 + float(p.get("mean_shift_weight", 0.2)) * z(t2_test, t2_train))
        self.score = np.nan_to_num(score.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def anomaly_score(self):
        return self.score
