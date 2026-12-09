"""EasyTSAD adapter for the released DyEdgeGAT graph reconstruction model."""
from types import SimpleNamespace

import copy
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import dense_to_sparse

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.src.config import cfg
from .upstream.src.model.dyedgegat import DyEdgeGAT as OfficialDyEdgeGAT


class DyEdgeGAT(BaseMethod):
    """Dynamic edge graph attention reconstruction with EasyTSAD alignment."""

    def __init__(self, params):
        self.params = dict(params)
        self.device = self._device(self.params.get("device", "auto"))
        self.model = None
        self._scores = None
        self._scaler = None
        self._channels = None
        self._measurement_indices = None
        self._control_indices = []

    @staticmethod
    def _device(value):
        if value in (None, "auto"):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(value)

    @staticmethod
    def _values(value, name):
        x = np.asarray(value, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[1] == 0 or len(x) == 0:
            raise ValueError(f"DyEdgeGAT {name} must be a nonempty time-by-channel array")
        if not np.isfinite(x).all():
            raise ValueError(f"DyEdgeGAT {name} must contain finite numeric values")
        return x

    @staticmethod
    def _indices(info, channels):
        """Read control identities when the dataset metadata supplies them."""
        if not isinstance(info, dict):
            return []
        raw = None
        for key in ("control_indices", "control_columns", "control_vars", "convars", "ocvar_indices"):
            if key in info:
                raw = info[key]
                break
        if raw is None:
            return []
        if isinstance(raw, (int, np.integer)):
            raw = [int(raw)]
        if not isinstance(raw, (list, tuple)):
            return []
        result = []
        columns = info.get("columns", info.get("feature_names", []))
        for item in raw:
            if isinstance(item, (int, np.integer)):
                index = int(item)
            elif item in columns:
                index = columns.index(item)
            else:
                continue
            if 0 <= index < channels and index not in result:
                result.append(index)
        return result

    def _ordered(self, x, indices):
        if not indices:
            return x, [], list(range(x.shape[1]))
        measurements = [i for i in range(x.shape[1]) if i not in indices]
        order = indices + measurements
        return x[:, order], list(range(len(indices))), list(range(len(indices), len(order)))

    def _windows(self, x, pad=False):
        w = int(self.params.get("window_size", 15))
        if w < 2:
            raise ValueError("DyEdgeGAT window_size must be at least 2")
        if len(x) < w:
            if not pad:
                return np.empty((0, w, x.shape[1]), dtype=np.float32)
            x = np.concatenate((x, np.repeat(x[-1:], w - len(x), axis=0)), axis=0)
        return np.stack([x[i:i + w] for i in range(len(x) - w + 1)]).astype(np.float32)

    def _graphs(self, windows, edge_index, training=False):
        graphs = []
        n_controls = len(self._control_indices)
        for window in windows:
            node_values = window[:, n_controls:].T
            data = Data(x=torch.from_numpy(node_values),
                        y=torch.from_numpy(node_values.copy()),
                        edge_index=edge_index)
            if n_controls:
                data.c = torch.from_numpy(window[:, :n_controls].T)
            graphs.append(data)
        return graphs

    def _make_model(self, n_nodes, n_controls):
        p = self.params
        cfg.device = self.device
        cfg.dataset.window_size = int(p.get("window_size", 15))
        cfg.dataset.n_nodes = n_nodes
        cfg.dataset.ocvar_dim = n_controls
        cfg.dataset.add_self_loop = False
        cfg.model.dyedgegat.add_self_loop = False
        common = {
            "feat_input_node": 1, "feat_target_node": 1,
            "feat_input_edge": 1, "node_encoder_type": p.get("node_encoder_type", "gru"),
            "node_encoder_mode": p.get("node_encoder_mode", "simple"),
            "infer_temporal_edge": p.get("infer_temporal_edge", True),
            "temp_edge_hid_dim": p.get("temp_edge_hid_dim", 20),
            "temp_edge_embed_dim": p.get("temp_edge_embed_dim", 1),
            "temporal_window": p.get("temporal_window", 5),
            "use_time_encoding": p.get("use_time_encoding", True),
            "time_dim": p.get("time_dim", 5),
            "temp_node_embed_dim": p.get("temp_node_embed_dim", 10),
            "infer_static_graph": p.get("infer_graph", False),
            "learn_sys": p.get("learn_sys", True),
            "aug_feat_edge_attr": p.get("aug_feat_edge_attr", False),
            "num_gnn_layers": p.get("num_gnn_layers", 2),
            "gnn_embed_dim": p.get("gnn_embed_dim", 20),
            "gnn_type": p.get("gnn_type", "gin"),
            "dropout": p.get("dropout", 0.0),
            "do_encoder_norm": p.get("do_encoder_norm", True),
            "do_gnn_norm": p.get("do_gnn_norm", False),
            "do_decoder_norm": p.get("do_decoder_norm", False),
            "encoder_norm_type": p.get("encoder_norm_type", "layer"),
            "gnn_norm_type": p.get("gnn_norm_type", "batch"),
            "decoder_norm_type": p.get("decoder_norm_type", "layer"),
            "edge_aggr": p.get("edge_aggr", "dot"),
            "act": p.get("activation", "relu"),
            "aug_control": bool(n_controls),
            "flip_output": p.get("flip_output", True),
        }
        return OfficialDyEdgeGAT(**common).to(self.device)

    def _loss(self, recon, target):
        criterion = self.params.get("criterion", "mae").lower()
        return (recon - target).abs().mean() if criterion == "mae" else (recon - target).pow(2).mean()

    def train_valid_phase(self, tsTrain):
        self._scores = None
        train_raw = self._values(tsTrain.train, "training data")
        valid_raw = self._values(tsTrain.valid, "validation data")
        if valid_raw.shape[1] != train_raw.shape[1]:
            raise ValueError("DyEdgeGAT validation channel count differs from training")
        self._channels = train_raw.shape[1]
        self._control_indices = self._indices(getattr(tsTrain, "info", {}), self._channels)
        train_raw, _, measurement = self._ordered(train_raw, self._control_indices)
        valid_raw, _, _ = self._ordered(valid_raw, self._control_indices)
        self._measurement_indices = measurement
        normalize = bool(self.params.get("normalize", False))
        if normalize:
            cls = StandardScaler if self.params.get("scaler_type", "standard") == "standard" else MinMaxScaler
            self._scaler = cls().fit(train_raw)
            train_raw, valid_raw = self._scaler.transform(train_raw), self._scaler.transform(valid_raw)
        if np.array_equal(tsTrain.valid, tsTrain.train):
            split = max(int(len(train_raw) * 0.8), int(self.params.get("window_size", 15)) + 1)
            split = min(split, len(train_raw) - 1)
            valid_raw = train_raw[split:]
            train_raw = train_raw[:split]
        train_windows = self._windows(train_raw)
        valid_windows = self._windows(valid_raw)
        if not len(train_windows) or not len(valid_windows):
            raise ValueError("DyEdgeGAT needs complete training and validation windows")
        n_nodes = train_raw.shape[1] - len(self._control_indices)
        adjacency = np.ones((n_nodes, n_nodes), dtype=np.float32) - np.eye(n_nodes, dtype=np.float32)
        edge_index, _ = dense_to_sparse(torch.from_numpy(adjacency))
        train_loader = DataLoader(self._graphs(train_windows, edge_index, True), batch_size=int(self.params.get("batch_size", 64)), shuffle=True)
        valid_loader = DataLoader(self._graphs(valid_windows, edge_index), batch_size=int(self.params.get("batch_size", 64)), shuffle=False)
        torch.manual_seed(int(self.params.get("seed", 78)))
        self.model = self._make_model(n_nodes, len(self._control_indices))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.params.get("learning_rate", 1e-3)))
        epochs = int(self.params.get("max_epochs", 300))
        patience = int(self.params.get("early_stop_patience", 20))
        best, stale, best_state = float("inf"), 0, None
        report_progress("fit_start", device=self.device, epoch=0, epochs=epochs)
        for epoch in range(1, epochs + 1):
            self.model.train()
            for batch in progress_iter(train_loader, "fit", unit="batch", total=len(train_loader), device=self.device, epoch=epoch, epochs=epochs):
                batch = batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                recon = self.model(batch).squeeze(-1)
                loss = self._loss(recon, batch.y)
                loss.backward()
                optimizer.step()
            self.model.eval()
            total = 0.0
            with torch.no_grad():
                for batch in progress_iter(valid_loader, "validate", unit="batch", total=len(valid_loader), device=self.device, epoch=epoch, epochs=epochs):
                    batch = batch.to(self.device)
                    total += float(self._loss(self.model(batch).squeeze(-1), batch.y))
            val_loss = total / max(len(valid_loader), 1)
            if val_loss < best:
                best, stale, best_state = val_loss, 0, copy.deepcopy(self.model.state_dict())
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        report_progress("fit_complete", device=self.device, epoch=epoch, epochs=epochs)

    def _window_score(self, recon, batch, edge_index, edge_attr):
        n = int(cfg.dataset.n_nodes)
        error = (recon.squeeze(-1) - batch.y).abs()
        raw_weights = edge_attr.reshape(-1)
        finite_weights = torch.isfinite(raw_weights)
        # Temporal edge encoding can produce invalid values after a degenerate
        # batch. A nonfinite learned edge has no usable weight, so restore the
        # finite complete-graph baseline used by the upstream static branch.
        weights = torch.where(finite_weights, raw_weights.abs(), torch.ones_like(raw_weights))
        degree = torch.zeros(batch.x.shape[0], device=error.device)
        degree.index_add_(0, edge_index[0], weights)
        degree.index_add_(0, edge_index[1], weights)
        if not torch.isfinite(degree).all():
            raise ValueError("DyEdgeGAT produced nonfinite weighted graph degrees after edge-weight repair")
        # A zero weighted degree is valid when all incident learned weights are
        # zero. Its paper normalization is undefined; use a unit denominator so
        # the reconstruction error remains finite without division by zero.
        denominator = torch.where(degree > 0, degree, torch.ones_like(degree))
        normalized = error / denominator.reshape(-1, 1)
        if not torch.isfinite(normalized).all():
            raise ValueError("DyEdgeGAT produced nonfinite reconstruction scores")
        return normalized.reshape(-1, n, error.shape[1]).mean((1, 2))

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError("DyEdgeGAT must be fitted before scoring")
        raw = self._values(tsData.test, "test data")
        if raw.shape[1] != self._channels:
            raise ValueError("DyEdgeGAT test channel count differs from training")
        raw, _, _ = self._ordered(raw, self._control_indices)
        if self._scaler is not None:
            raw = self._scaler.transform(raw)
        windows = self._windows(raw, pad=True)
        n_nodes = raw.shape[1] - len(self._control_indices)
        adjacency = np.ones((n_nodes, n_nodes), dtype=np.float32) - np.eye(n_nodes, dtype=np.float32)
        edge_index, _ = dense_to_sparse(torch.from_numpy(adjacency))
        loader = DataLoader(self._graphs(windows, edge_index), batch_size=int(self.params.get("batch_size", 64)), shuffle=False)
        values = []
        report_progress("score_start", device=self.device)
        self.model.eval()
        with torch.no_grad():
            for batch in progress_iter(loader, "score", unit="batch", total=len(loader), device=self.device):
                batch = batch.to(self.device)
                recon, learned_edges, edge_attr = self.model(batch, return_graph=True)
                values.extend(self._window_score(recon, batch, learned_edges, edge_attr).cpu().numpy())
        scores = np.asarray(values, dtype=np.float64)
        if len(raw) < int(self.params.get("window_size", 15)):
            scores = np.repeat(scores[:1], len(raw))
        else:
            scores = np.pad(scores, (int(self.params.get("window_size", 15)) - 1, 0), mode="edge")[:len(raw)]
        if scores.shape != (len(raw),) or not np.isfinite(scores).all():
            raise ValueError("DyEdgeGAT returned invalid aligned scores")
        self._scores = scores
        report_progress("score_complete", device=self.device)

    def anomaly_score(self):
        if self._scores is None:
            raise RuntimeError("DyEdgeGAT has no scores; call test_phase first")
        return self._scores
