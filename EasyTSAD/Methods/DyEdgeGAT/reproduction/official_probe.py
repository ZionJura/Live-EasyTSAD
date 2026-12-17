"""Thin deterministic bridge for dynamic comparison with retained DyEdgeGAT source.

The controller supplies ``module`` from the retained upstream model source. This
bridge only creates in-memory graph batches, runs the retained model, and
returns one aligned score per supplied value timestamp.
"""

import copy
import random

import numpy as np


def _rows(value, name):
    value = np.asarray(value, dtype=np.float32)
    if value.ndim == 1:
        value = value[:, None]
    if value.ndim != 2 or value.shape[1] < 2 or len(value) == 0:
        raise ValueError(f"{name} must be a nonempty multivariate time-by-channel array")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values")
    return value


def _windows(values, window):
    if len(values) < window:
        values = np.concatenate(
            (values, np.repeat(values[-1:], window - len(values), axis=0)), axis=0
        )
    return np.stack(
        [values[i : i + window] for i in range(len(values) - window + 1)]
    ).astype(np.float32)


def _graphs(torch, Data, windows, edge_index):
    return [
        Data(
            x=torch.from_numpy(window.T),
            y=torch.from_numpy(window.T.copy()),
            edge_index=edge_index,
        )
        for window in windows
    ]


def score(module, probe):
    """Run the retained official model on deterministic train and value arrays."""
    import torch
    from torch_geometric.loader import DataLoader
    from torch_geometric.utils import dense_to_sparse

    train = _rows(probe["train"], "train")
    values = _rows(probe["values"], "values")
    if train.shape[1] != values.shape[1]:
        raise ValueError("train and values must have the same channel count")

    params = dict(probe.get("params", {}))
    window = int(params.get("window_size", 15))
    if window < 2:
        raise ValueError("window_size must be at least 2")
    seed = int(params.get("seed", 78))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = getattr(module, "cfg", None)
    model_class = getattr(module, "DyEdgeGAT", None)
    if cfg is None or model_class is None:
        raise ValueError("Bound module must expose the retained cfg and DyEdgeGAT")
    device_name = params.get("device", "cpu")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    cfg.device = device
    cfg.dataset.window_size = window
    cfg.dataset.n_nodes = train.shape[1]
    cfg.dataset.ocvar_dim = 0
    cfg.dataset.add_self_loop = False
    cfg.model.dyedgegat.add_self_loop = False

    adjacency = np.ones((train.shape[1], train.shape[1]), dtype=np.float32)
    adjacency -= np.eye(train.shape[1], dtype=np.float32)
    edge_index, _ = dense_to_sparse(torch.from_numpy(adjacency))
    train_loader = DataLoader(
        _graphs(torch, __import__("torch_geometric.data", fromlist=["Data"]).Data,
                _windows(train, window), edge_index),
        batch_size=int(params.get("batch_size", 64)), shuffle=False,
    )
    test_loader = DataLoader(
        _graphs(torch, __import__("torch_geometric.data", fromlist=["Data"]).Data,
                _windows(values, window), edge_index),
        batch_size=int(params.get("batch_size", 64)), shuffle=False,
    )

    model = model_class(
        feat_input_node=1,
        feat_target_node=1,
        feat_input_edge=1,
        node_encoder_type=params.get("node_encoder_type", "gru"),
        node_encoder_mode=params.get("node_encoder_mode", "simple"),
        infer_temporal_edge=True,
        temp_edge_hid_dim=int(params.get("temp_edge_hid_dim", 20)),
        temp_edge_embed_dim=1,
        temporal_window=int(params.get("temporal_window", 5)),
        use_time_encoding=True,
        time_dim=int(params.get("time_dim", 5)),
        temp_node_embed_dim=int(params.get("temp_node_embed_dim", 10)),
        infer_static_graph=False,
        learn_sys=True,
        aug_feat_edge_attr=False,
        num_gnn_layers=int(params.get("num_gnn_layers", 2)),
        gnn_embed_dim=int(params.get("gnn_embed_dim", 20)),
        gnn_type=params.get("gnn_type", "gin"),
        dropout=0.0,
        do_encoder_norm=True,
        do_gnn_norm=False,
        do_decoder_norm=False,
        encoder_norm_type="layer",
        gnn_norm_type="batch",
        decoder_norm_type="layer",
        edge_aggr="dot",
        act="relu",
        aug_control=False,
        flip_output=True,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(params.get("learning_rate", 1e-3))
    )
    model.train()
    for _ in range(int(params.get("epochs", 1))):
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch).squeeze(-1) - batch.y).abs().mean()
            loss.backward()
            optimizer.step()

    model.eval()
    scores = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            recon, edge_index_out, edge_attr = model(batch, return_graph=True)
            error = (recon.squeeze(-1) - batch.y).abs()
            weights = edge_attr.reshape(-1)
            weights = torch.where(torch.isfinite(weights), weights.abs(), torch.ones_like(weights))
            degree = torch.zeros(batch.x.shape[0], device=device)
            degree.index_add_(0, edge_index_out[0], weights)
            degree.index_add_(0, edge_index_out[1], weights)
            denominator = torch.where(degree > 0, degree, torch.ones_like(degree))
            scores.extend(
                (error / denominator.reshape(-1, 1))
                .reshape(-1, train.shape[1], window)
                .mean((1, 2))
                .cpu().numpy()
            )

    scores = np.asarray(scores, dtype=np.float64)
    if len(values) < window:
        aligned = np.repeat(scores[:1], len(values))
    else:
        aligned = np.pad(scores, (window - 1, 0), mode="edge")[: len(values)]
    if aligned.shape != (len(values),) or not np.isfinite(aligned).all():
        raise ValueError("official DyEdgeGAT probe returned invalid aligned scores")
    return aligned
