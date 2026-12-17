"""Thin dynamic bridge for the retained official ALoRa-T solver.

The controller must bind ``module`` to upstream/solver.py.  This bridge creates
its deterministic loaders, invokes the official Solver model/train/test code,
and captures the final upstream score before later evaluation code runs.
"""
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from EasyTSAD.Runtime.Progress import report_progress


class _ScoreCaptured(Exception):
    pass


def score(module, probe):
    """Run the official implementation and return its aligned anomaly scores."""
    if not hasattr(module, "Solver") or not hasattr(module, "EarlyStopping"):
        raise ValueError("official probe requires the bound upstream/solver.py module")
    if "train" not in probe or "values" not in probe:
        raise ValueError("ALoRa_T official probe requires train and values arrays")

    train = np.asarray(probe["train"], dtype=np.float64)
    values = np.asarray(probe["values"], dtype=np.float64)
    if train.ndim != 2 or values.ndim != 2 or train.shape[1] != values.shape[1]:
        raise ValueError("train and values must be time-major arrays with matching channels")
    channels = train.shape[1]
    window, batch_size = 20, 256
    width = min(702, 512, channels * (channels - 1) // 2)
    if width < 8 or width % 2 or min(len(train), len(values)) < window:
        raise ValueError("probe requires complete windows and an even pair width of at least 8")

    train = np.nan_to_num(train)
    values = np.nan_to_num(values)
    report_progress("official scaler fit begin", unit="fit")
    scaler = StandardScaler().fit(train)
    train, values = scaler.transform(train), scaler.transform(values)
    report_progress("official scaler fit complete", unit="fit")

    def loader(array):
        windows = np.stack(
            [array[i:i + window] for i in range(len(array) - window + 1)]
        ).astype(np.float32)
        labels = np.zeros((len(windows), window), dtype=np.float32)
        return DataLoader(
            TensorDataset(torch.from_numpy(windows), torch.from_numpy(labels)),
            batch_size=batch_size,
            shuffle=False,
        )

    random.seed(52)
    np.random.seed(52)
    torch.manual_seed(52)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(52)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    with tempfile.TemporaryDirectory(prefix="alora_official_probe_") as tmp:
        solver = module.Solver.__new__(module.Solver)
        solver.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        solver.win_size, solver.batch_size = window, batch_size
        solver.input_c = solver.output_c = channels
        solver.d_model, solver.lr, solver.num_epochs = 702, 1e-4, 5
        solver.rank_threshold, solver.dataset = 0.01, "probe"
        solver.model_save_path, solver.results_path = tmp, tmp
        solver.train_loader = loader(train)
        solver.test_loader = solver.thre_loader = loader(values)
        solver.criterion = torch.nn.MSELoss()
        solver.build_model()

        report_progress("official fit begin", unit="fit")
        solver.train()
        report_progress("official fit complete", unit="fit")

        captured = []
        test_code = module.Solver.test.__code__

        def trace(frame, event, arg):
            if frame.f_code is test_code and event == "line" and "AScore_t" in frame.f_locals:
                result = frame.f_locals.get("AScore")
                if isinstance(result, np.ndarray):
                    captured.append(result.copy())
                    raise _ScoreCaptured()
            return trace

        report_progress("official score begin", unit="score")
        previous = sys.gettrace()
        try:
            sys.settrace(trace)
            try:
                solver.test()
            except _ScoreCaptured:
                pass
        finally:
            sys.settrace(previous)
        report_progress("official score complete", unit="score")

        if len(captured) != 1 or captured[0].shape != (len(values),):
            raise RuntimeError("upstream solver did not produce an aligned score")
        return captured[0]
