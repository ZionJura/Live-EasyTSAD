"""EasyTSAD adapter for the official AxonAD detector."""
import random
from types import FunctionType

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.TSB_AD.models import AxonAD as upstream


class _ProgressLoader:
    def __init__(self, loader, step, detector, per_epoch=False):
        self.loader = loader
        self.step = step
        self.detector = detector
        self.per_epoch = per_epoch
        self.epoch = 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        if self.per_epoch:
            self.epoch += 1
        return iter(progress_iter(
            self.loader, self.step, unit="batch", total=len(self.loader),
            device=self.detector.device,
            epoch=self.epoch if self.per_epoch else None,
            epochs=self.detector.epochs if self.per_epoch else None,
        ))


def _make_detector(params, features):
    # Instrument the upstream scoring and calibration functions with private
    # globals; loaders elsewhere in the process are unaffected.
    state = {"mode": "fit", "loaders": 0, "detector": None}

    def loader_factory(*args, **kwargs):
        loader = DataLoader(*args, **kwargs)
        if state["mode"] == "score":
            step, per_epoch = "score", False
        else:
            index = state["loaders"]
            state["loaders"] += 1
            step, per_epoch = (("fit", True), ("validation", True),
                               ("calibration", False))[index]
        return _ProgressLoader(loader, step, state["detector"], per_epoch)

    private_globals = dict(vars(upstream))
    private_globals["DataLoader"] = loader_factory

    def instrument(function):
        copy = FunctionType(function.__code__, private_globals, function.__name__,
                            function.__defaults__, function.__closure__)
        copy.__kwdefaults__ = function.__kwdefaults__
        return copy

    class InstrumentedDetector(upstream.TCNTransformer):
        _calibrate = instrument(upstream.TCNTransformer._calibrate)
        decision_function = instrument(upstream.TCNTransformer.decision_function)

        def fit(self, data):
            split = int((1 - self.validation_size) * len(data))
            if split <= self.win_size or len(data) - split < self.win_size:
                tsTrain, tsValid = data, data[:0]
            else:
                tsTrain, tsValid = data[:split], data[split:]

            train_loader = loader_factory(
                upstream.ReconstructDataset(tsTrain, window_size=self.win_size),
                batch_size=self.batch_size, shuffle=True)
            if len(tsValid):
                valid_data = upstream.ReconstructDataset(tsValid, window_size=self.win_size)
            else:
                # ReconstructDataset cannot stack zero windows. An empty dataset
                # makes the upstream validation guard skip validation as intended.
                empty = torch.empty((0, self.win_size, self.feats), dtype=torch.float32)
                valid_data = TensorDataset(empty, empty)
            valid_loader = loader_factory(valid_data, batch_size=self.batch_size, shuffle=False)

            for epoch in range(1, self.epochs + 1):
                self.model.train()
                loop = upstream.tqdm.tqdm(train_loader, leave=True)
                for d, _ in loop:
                    d = d.to(self.device)
                    rec, q_real, q_pred, k, q_tgt, tmask = self.model(d)
                    L_rec = self.mse(rec, d)
                    L_jepa = self._jepa_masked_loss(q_tgt, q_pred, tmask)
                    s_rec, s_kl = self.model.s_rec, self.model.s_kl
                    loss = torch.exp(-s_rec) * L_rec + s_rec + torch.exp(-s_kl) * L_jepa + s_kl
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.opt.step()
                    self.model.ema_update_target()
                    with torch.no_grad():
                        tail_jepa = self._jepa_tail_dist(q_tgt, q_pred).mean().item()
                        tail_kl = self._kl_tail(q_real, q_pred, k).mean().item()
                    loop.set_description(f"Epoch [{epoch}/{self.epochs}]")
                    loop.set_postfix(rec=float(L_rec.item()), jepa=float(L_jepa.item()),
                                     tail_jepa=float(tail_jepa), tail_kl=float(tail_kl),
                                     tau=float(self.model.tau().item()), s_rec=float(s_rec.item()),
                                     s_kl=float(s_kl.item()), loss=float(loss.item()))

                if len(valid_loader) > 0:
                    self.model.eval()
                    val_rec_sum, val_jepa_sum, val_loss_sum, n_batches = 0.0, 0.0, 0.0, 0
                    with torch.no_grad():
                        for d, _ in valid_loader:
                            d = d.to(self.device)
                            rec, q_real, q_pred, k, q_tgt, _ = self.model(d)
                            v_rec = self.mse(rec, d)
                            v_jepa = self._jepa_tail_dist(q_tgt, q_pred).mean()
                            s_rec, s_kl = self.model.s_rec, self.model.s_kl
                            v_loss = torch.exp(-s_rec) * v_rec + s_rec + torch.exp(-s_kl) * v_jepa + s_kl
                            val_rec_sum += float(v_rec.item())
                            val_jepa_sum += float(v_jepa.item())
                            val_loss_sum += float(v_loss.item())
                            n_batches += 1
                    val_rec_avg = val_rec_sum / n_batches
                    val_jepa_avg = val_jepa_sum / n_batches
                    val_loss_avg = val_loss_sum / n_batches
                    self.early_stopping(val_rec_avg, self.model)
                    print(f"[VAL] rec={val_rec_avg:.6f}  jepa_tail={val_jepa_avg:.6f}  loss={val_loss_avg:.6f}")
                    if self.early_stopping.early_stop:
                        print("Early stopping triggered")
                        break
            self._calibrate(tsTrain)

    keys = ("win_size", "d_model", "num_heads", "batch_size", "epochs", "patience",
            "lr", "validation_size", "kl_tail_k", "forecast_steps")
    detector = InstrumentedDetector(feats=features, **{k: params[k] for k in keys})
    state["detector"] = detector
    return detector, state


def _values(data, name):
    values = np.asarray(data, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError(f"AxonAD {name} must have shape [time] or [time, channels]")
    if not np.isfinite(values).all():
        raise ValueError(f"AxonAD {name} must contain only finite values")
    return values


class AxonAD(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.detector = None
        self._state = None
        self._score = None
        self.features = None

    def train_valid_phase(self, tsTrain):
        self.detector = None
        self._score = None
        data = _values(tsTrain.train, "training data")
        window = int(self.params["win_size"])
        validation_size = float(self.params["validation_size"])
        if window < 2 or not 0 < validation_size < 1:
            raise ValueError("AxonAD requires win_size >= 2 and 0 < validation_size < 1")
        if len(data) < window:
            raise ValueError("AxonAD training data must contain at least win_size points")
        seed = int(self.params.get("seed", 2024))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.features = data.shape[1]
        detector, state = _make_detector(self.params, self.features)
        report_progress("fit_start", device=detector.device)
        detector.fit(data)
        report_progress("fit_complete", device=detector.device)
        self.detector, self._state = detector, state

    def test_phase(self, tsData):
        self._score = None
        if self.detector is None:
            raise RuntimeError("AxonAD must be fitted before scoring")
        data = _values(tsData.test, "test data")
        if data.shape[1] != self.features:
            raise ValueError("AxonAD test channels must match training channels")
        if len(data) < self.params["win_size"]:
            raise ValueError("AxonAD test data must contain at least win_size points")
        self._state["mode"] = "score"
        report_progress("score_start", device=self.detector.device)
        scores = np.asarray(self.detector.decision_function(data))
        report_progress("score_complete", device=self.detector.device)
        if scores.shape != (len(data),) or not np.isfinite(scores).all():
            raise ValueError("AxonAD returned invalid or misaligned anomaly scores")
        self._score = scores

    def anomaly_score(self):
        return self._score
