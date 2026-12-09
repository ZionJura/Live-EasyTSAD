"""EasyTSAD adapter for the official ProtoX-AD sample detector.

Continuous inputs use stride-one trailing windows. Test prefixes are left
padded with their first value; training and validation use complete windows.
The generic window length and neural transformation count are adapter choices.
"""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _upstream_modules():
    """Load upstream's absolute local imports without retaining global aliases."""
    root = Path(__file__).resolve().parent / "upstream" / "src"
    names = ("datasets", "utils", "models", "transformations")
    previous = {name: sys.modules.get(name) for name in names}
    loaded = {}
    try:
        for name in names:
            spec = importlib.util.spec_from_file_location(
                f"{__package__}._upstream_{name}", root / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
    finally:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return loaded


class _Windows(Dataset):
    def __init__(self, values, width, pad=False):
        self.values = values
        self.width = width
        self.pad = pad

    def __len__(self):
        return len(self.values) if self.pad else len(self.values) - self.width + 1

    def __getitem__(self, index):
        if self.pad:
            end = index + 1
            start = max(0, end - self.width)
            window = self.values[start:end]
            if len(window) < self.width:
                window = np.concatenate((np.repeat(self.values[:1], self.width - len(window), axis=0), window))
        else:
            window = self.values[index:index + self.width]
        return torch.from_numpy(np.ascontiguousarray(window))


def _series(values, name, channels=None):
    x = np.asarray(values, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError(f"{name} must be a nonempty (time,) or (time, channels) array")
    if channels is not None and x.shape[1] != channels:
        raise ValueError(f"{name} has {x.shape[1]} channels; expected {channels}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains nonfinite values")
    return x


def _instrumented_model(upstream):
    class InstrumentedProtoXAD(upstream.ProtoXAD):
        @torch.no_grad()
        def kmeans_init_prototypes(self, batch_size=64, max_batches=None):
            from sklearn.cluster import KMeans
            device = next(self._net.parameters()).device
            net = self._net
            net.eval()
            count = net.n_transforms
            latent = [[] for _ in range(count)]
            total = len(self.train_loader) if max_batches is None else min(len(self.train_loader), max_batches)
            import itertools
            batches = itertools.islice(self.train_loader, total)
            for batch in progress_iter(batches, "initialize prototype embeddings", unit="batch", total=total, device=device):
                batch = batch.to(device)
                aug = net.transformations.generate(batch)
                y = torch.repeat_interleave(torch.arange(count, device=device), batch.size(0))
                repre, _ = net.encoder(aug)
                for k in range(count):
                    mask = y == k
                    if mask.any():
                        latent[k].append(repre[mask].cpu())
            matrices = [torch.cat(group, dim=0).numpy() if group else None for group in latent]
            prototypes = []
            for k in progress_iter(range(count), "initialize prototypes", unit="class", total=count, device=device):
                # sklearn KMeans.fit has no progress callback; the class count
                # advances only after the complete fit returns.
                report_progress("KMeans.fit start", device=device)
                kmeans = KMeans(n_clusters=net.num_prototypes_per_class, n_init=10, max_iter=500, random_state=0)
                kmeans.fit(matrices[k])
                report_progress("KMeans.fit end", device=device)
                prototypes.append(torch.tensor(kmeans.cluster_centers_, dtype=torch.float32))
            net.prototype_vectors.data.copy_(torch.cat(prototypes, dim=0).to(device))

        def train_model(self, max_epochs=1000, verbose=False):
            self.train()
            optimizer = torch.optim.Adam(self._net.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-7)
            device = next(self._net.parameters()).device
            for epoch in range(1, max_epochs + 1):
                cum_loss = 0
                for batch in progress_iter(self.train_loader, "fit", unit="batch", device=device, epoch=epoch, epochs=max_epochs):
                    optimizer.zero_grad()
                    repeats = self._net.get_training_repeats()
                    y = torch.repeat_interleave(torch.arange(self.n_transforms), batch.shape[0]).repeat(repeats)
                    loss = self.training_step(batch.to(device), y=y, training=True)
                    loss.backward()
                    optimizer.step()
                    cum_loss += loss.item()
                self.eval()
                with torch.no_grad():
                    val_loss = np.mean(self._scores(self.val_loader, True, False, epoch, max_epochs))
                self.train()
                scheduler.step(val_loss)
                if verbose and (epoch - 1) % 5 == 0:
                    print(f"Epoch #{epoch - 1}: loss={cum_loss}, val_loss={val_loss}")
                if optimizer.param_groups[0]["lr"] <= 1e-5:
                    print(f"Epoch #{epoch - 1} Early Stopping")
                    break

        def _scores(self, loader, training, identity_only, epoch=None, epochs=None):
            device = next(self._net.parameters()).device
            scores = []
            step = "validate" if training else "score"
            with torch.no_grad():
                for sample in progress_iter(loader, step, unit="batch", device=device, epoch=epoch, epochs=epochs):
                    y = (torch.zeros(1, dtype=torch.long, device=device) if identity_only
                         else torch.arange(self.n_transforms, device=device))
                    score = self.training_step(sample.to(device), y=y, training=training, identity_only=identity_only)
                    scores.append(score.item())
            return scores

        def compute_scores(self, val_loader=None, identity_only_test=True):
            if val_loader is not None:
                return self._scores(self.val_loader, True, False)
            return self._scores(self.test_loader, False, identity_only_test)

    return InstrumentedProtoXAD


class ProtoX_AD(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.width = int(params.get("window_size", 32))
        self.max_epochs = int(params.get("max_epochs", 1000))
        self.n_prototypes = int(params.get("num_prototypes_per_class", 3))
        self.latent_dims = int(params.get("latent_dims", 320))
        self.seed = int(params.get("seed", 0))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        if self.width < 2 or self.max_epochs < 1 or self.n_prototypes < 1:
            raise ValueError("window_size must be >= 2; max_epochs and num_prototypes_per_class must be positive")
        self.model = None
        self.score = None

    def train_valid_phase(self, tsTrain):
        modules = _upstream_modules()
        upstream = modules["models"]
        transforms = modules["transformations"]
        train = _series(tsTrain.train, "train")
        self.channels = train.shape[1]
        if len(train) - self.width + 1 < self.n_prototypes:
            raise ValueError("training split must contain at least num_prototypes_per_class complete windows")
        valid_raw = getattr(tsTrain, "valid", None)
        valid = train if valid_raw is None or np.asarray(valid_raw).size == 0 else _series(valid_raw, "valid", self.channels)
        if len(valid) < self.width:
            raise ValueError("validation split must contain at least one complete window")
        train_data = _Windows(train, self.width)
        val_data = _Windows(valid, self.width)
        torch.set_num_threads(int(self.params.get("num_threads", 1)))
        modules["utils"].set_seed(self.seed)
        family = str(self.params.get("transformation_type", "neural")).lower()
        if family == "neural":
            count = int(self.params.get("n_transforms", 4))
            if count < 2:
                raise ValueError("n_transforms must be at least 2")
            transformation = transforms.Transformations(x_dim=self.channels, n_transforms=count)
        elif family == "manual":
            dataset = str(self.params.get("manual_dataset", ""))
            choices = {"UMD": (transforms.UMDTransformations, 9), "GTA": (transforms.TransformationsTemperature, 5), "Yorkshire": (transforms.TransformationsYorkshire, 4)}
            if dataset not in choices:
                raise ValueError("manual transformations require manual_dataset = UMD, GTA, or Yorkshire")
            if dataset == "UMD" and 8 < self.width < 22:
                raise ValueError("UMD manual transformations require window_size >= 22")
            factory, count = choices[dataset]
            transformation = factory()
        else:
            raise ValueError("transformation_type must be neural or manual")
        modules["utils"].set_seed(self.seed)
        # Upstream constructs the network on CPU and immediately runs KMeans.
        # Keep its module-level device consistent during initialization, then move
        # the model and its unregistered identity tensor together to the target.
        upstream.device = torch.device("cpu")
        model_class = _instrumented_model(upstream)
        report_progress("model initialization start", device="cpu")
        self.model = model_class(seq_len=self.width, latent_dims=self.latent_dims, input_dims=self.channels,
                                 train_data=train_data, val_data=val_data, test_data=val_data,
                                 n_transforms=count, transformations=transformation,
                                 num_prototypes_per_class=self.n_prototypes)
        report_progress("model initialization end", device="cpu")
        self.model.to(self.device)
        self.model._net.prototype_class_identity = self.model._net.prototype_class_identity.to(self.device)
        upstream.device = self.device
        report_progress("train_model start", device=self.device)
        self.model.train_model(max_epochs=self.max_epochs, verbose=bool(self.params.get("verbose", False)))
        report_progress("train_model end", device=self.device)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("train_valid_phase must be called before test_phase")
        data = _series(tsData.test, "test", self.channels)
        self.model.test_loader = DataLoader(_Windows(data, self.width, pad=True), batch_size=1, shuffle=False)
        self.model.eval()
        report_progress("compute_scores start", device=self.device)
        score = np.asarray(self.model.compute_scores(), dtype=np.float64)
        report_progress("compute_scores end", device=self.device)
        if score.shape != (len(data),) or not np.isfinite(score).all():
            raise ValueError("ProtoX-AD returned misaligned or nonfinite scores")
        self.score = score

    def anomaly_score(self):
        return self.score
