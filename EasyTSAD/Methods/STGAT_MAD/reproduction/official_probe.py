"""Thin dynamic bridge for the retained official STGAT-MAD source tree."""
import importlib
import importlib.util
from contextlib import contextmanager
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace

import numpy as np


@contextmanager
def _official(module):
    module_path = Path(module.__file__).resolve()
    roots = [module_path.parent / "upstream", module_path.parent]
    roots.extend(module_path.parents)
    root = next((candidate for candidate in roots
                 if (candidate / "main.py").is_file()
                 and (candidate / "build_data.py").is_file()
                 and (candidate / "stgat.py").is_file()), None)
    if root is None:
        raise ValueError("Bound module is not inside the retained STGAT tree")

    names = ("stgat", "modules", "build_data", "net_struct", "preprocess", "pytool", "eval_methods")
    prefix = "_stgat_probe_official"
    saved = {key: value for key, value in sys.modules.items()
             if key in names or key == prefix or key.startswith(prefix + ".")}
    for key in saved:
        del sys.modules[key]
    sys.path.insert(0, str(root))
    try:
        package = ModuleType(prefix)
        package.__path__ = [str(root)]
        sys.modules[prefix] = package
        stgat = importlib.import_module(prefix + ".stgat")
        sys.modules["stgat"] = stgat
        spec = importlib.util.spec_from_file_location(prefix + ".main", root / "main.py")
        main = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = main
        spec.loader.exec_module(main)
        yield main, importlib.import_module("build_data")
    finally:
        sys.path.remove(str(root))
        for key in list(sys.modules):
            if key in names or key == prefix or key.startswith(prefix + "."):
                del sys.modules[key]
        sys.modules.update(saved)


def _rows(data):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[1] == 0 or not np.isfinite(data).all():
        raise ValueError("Expected finite time-by-feature arrays")
    return data


def score(module, probe):
    import pandas as pd
    import torch
    from sklearn.preprocessing import MinMaxScaler

    params = probe.get("params", {})
    train, values = _rows(probe["train"]), _rows(probe["values"])
    if train.shape[1] != values.shape[1]:
        raise ValueError("train and values must have matching feature counts")
    window = int(params.get("slide_win", 30))
    stride = int(params.get("slide_stride", 1))
    if window < 1 or stride < 1 or len(train) <= window:
        raise ValueError("Training requires complete windows and positive stride")
    seed = int(params.get("random_seed", 12))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if params.get("normalize", True):
        scaler = MinMaxScaler().fit(train)
        train = scaler.transform(train)
        if len(values):
            values = scaler.transform(values)
    if len(values) <= window:
        return np.zeros(len(values), dtype=np.float64)

    batch = int(params.get("batch", 32))
    val_ratio = float(params.get("val_ratio", 0.1))
    n_windows = len(range(window, len(train), stride))
    if batch < 1 or int(n_windows * val_ratio) < 1 or int(n_windows * (1 - val_ratio)) < 1:
        raise ValueError("Training requires nonempty training and validation splits")
    device_name = params.get("device", "cpu")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    config = SimpleNamespace(
        device=torch.device(device_name), epoch=int(params.get("epoch", 1)),
        lr=float(params.get("lr", 0.001)), scale_scores=bool(params.get("scale_scores", True)),
        kernel_size=int(params.get("kernel_size", 7)), layer_numb=int(params.get("layer_numb", 2)),
        lstm_n_layers=int(params.get("lstm_n_layers", 2)), lstm_hid_dim=int(params.get("lstm_hid_dim", 64)),
        recon_n_layers=int(params.get("recon_n_layers", 2)), recon_hid_dim=int(params.get("recon_hid_dim", 150)),
        dropout=float(params.get("dropout", 0.3)), alpha=float(params.get("alpha", 0.2)),
        slide_win=window)

    with _official(module) as (main, data):
        net = importlib.import_module("net_struct")
        pre = importlib.import_module("preprocess")
        names = [str(i) for i in range(train.shape[1])]
        fc = {name: [other for other in names if other != name] for name in names}
        temporal = list(range(window))
        fc_edges = pre.build_loc_net(fc, names, feature_map=names.copy())
        tc_edges = pre.build_loc_net(net.get_tc_graph_struc(window), temporal, feature_map=temporal.copy())
        edges = (torch.tensor(fc_edges, dtype=torch.long), torch.tensor(tc_edges, dtype=torch.long))
        data_cfg = {"slide_win": window, "slide_stride": stride}
        train_data = data.TimeDataset(pd.DataFrame(train, columns=names), edges, mode="train", config=data_cfg)
        test_data = data.TimeDataset(pd.DataFrame(np.column_stack((values, np.zeros(len(values)))),
                                                  columns=names + ["attack"]), edges, mode="test", config=data_cfg)
        train_loader, val_loader = data.get_loaders(train_data, seed, batch, val_ratio=val_ratio)
        test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch, shuffle=False, num_workers=0)
        runner = main.Main.__new__(main.Main)
        runner.config, runner.target_dims = config, None
        runner.train_dataloader, runner.val_dataloader = train_loader, val_loader
        runner.stgat = main.STGAT(train.shape[1], window, train.shape[1],
                                  kernel_size=config.kernel_size, layer_numb=config.layer_numb,
                                  lstm_n_layers=config.lstm_n_layers, lstm_hid_dim=config.lstm_hid_dim,
                                  recon_n_layers=config.recon_n_layers, recon_hid_dim=config.recon_hid_dim,
                                  dropout=config.dropout, alpha=config.alpha).to(config.device)
        runner.early_stopping = main.EarlyStopping(patience=10, verbose=False, delta=0.00001)
        runner.early_stopping.save_checkpoint = lambda loss, model: None
        original_save, original_args = main.np.save, main.__dict__.get("args")
        main.args = SimpleNamespace(lr=config.lr)
        runner.save_path = ""
        try:
            main.np.save = lambda *args, **kwargs: None
            main.Main.train(runner)
            recons, actual, _ = main.Main.predict(runner, test_loader)
            frame, _ = main.Main.get_score(runner, recons, actual)
        finally:
            main.np.save = original_save
            if original_args is None:
                main.__dict__.pop("args", None)
            else:
                main.args = original_args
        scores = np.asarray(frame["A_Score_Global"], dtype=np.float64)

    result = np.zeros(len(values), dtype=np.float64)
    if scores.shape != (len(values) - window,) or not np.isfinite(scores).all():
        raise ValueError("Official STGAT returned invalid scores")
    result[window:] = scores
    return result
