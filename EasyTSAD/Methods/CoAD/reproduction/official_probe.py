"""Source-bound CoAD probe; training/inference logic remains in upstream.

Bind model/patch_soft_mask.py and put its upstream root on PYTHONPATH before
loading it (its imports are absolute). This bridge follows the TSB-AD runner,
not the dataset-specific UCR score normalization/early stopping.
"""
from pathlib import Path
import importlib
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from EasyTSAD.Runtime.Progress import progress_iter, report_progress


def _array(values):
    data = np.asarray(values, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[1] != 1 or not len(data):
        raise ValueError("CoAD probe requires nonempty univariate input")
    if not np.isfinite(data).all():
        raise ValueError("CoAD probe input must be finite")
    return data


def score(module, probe):
    """Fit official CoAD on probe['train'] and score probe['values']."""
    source = Path(module.__file__).resolve()
    root = next((p for p in source.parents
                 if (p / "model/patch_soft_mask.py").is_file()
                 and (p / "toolkit/utils.py").is_file()), None)
    if root is None or not hasattr(module, "PatchFrequencyMask"):
        raise ValueError("Bind upstream/model/patch_soft_mask.py (with upstream on PYTHONPATH)")
    model_class = module.PatchFrequencyMask
    if Path(sys.modules[model_class.__module__].__file__).resolve() != root / "model/patch_soft_mask.py":
        raise ValueError("PatchFrequencyMask must come from the bound upstream checkout")

    sys.path.insert(0, str(root))
    try:
        utils = importlib.import_module("toolkit.utils")
        scoring = importlib.import_module("toolkit.get_anomaly_score")
        for imported in (utils, scoring):
            if root not in Path(imported.__file__).resolve().parents:
                raise ValueError("Foreign toolkit module in probe process")
    finally:
        sys.path.pop(0)

    params = dict(probe.get("params", {}))
    patch = int(params.get("patch_size", 8))
    batch_size = int(params.get("batch_size", 128))
    epochs = int(params.get("epochs", 300))
    seed = int(params.get("seed", 46))
    if patch <= 0 or batch_size <= 0 or epochs <= 0:
        raise ValueError("patch_size, batch_size and epochs must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_train = _array(probe.get("train", probe["values"]))
    raw_test = _array(probe["values"])
    if len(raw_train) < patch:
        raise ValueError("CoAD training input must contain at least one patch")
    minimum = raw_train.min(axis=0)
    scale = raw_train.max(axis=0) - minimum
    scale[scale == 0] = 1.0
    train, test = (raw_train - minimum) / scale, (raw_test - minimum) / scale

    try:
        period = int(min(utils.find_length_rank(raw_test[:, 0], rank=1),
                         utils.find_period(raw_test[:, 0])))
    except (ValueError, OverflowError, ZeroDivisionError):
        period = 125
    period = max(1, min(period, len(train)))
    multiple = min(int(params.get("window_multiple", 4)), len(train) // period)
    window = max(patch, (period * multiple // patch) * patch)
    period = min(period, window)
    n = len(train)
    stride = 2 if n < 1000 else 6 if n < 10000 else 10 if n < 60000 else patch if n < 100000 else period

    def windows(data, stride_size):
        extra = max(0, window - len(data))
        padded = np.pad(data, ((extra, 0), (0, 0))) if extra else data
        converter = utils.SequenceWindowConversion(window, min(stride_size, window))
        return converter.sequence_to_windows(padded), converter, extra

    train_windows, _, _ = windows(train, stride)
    loader = DataLoader(TensorDataset(torch.from_numpy(train_windows)),
                        batch_size=batch_size, shuffle=True)
    model = model_class(patch_size=patch,
                        expansion_ratio=int(params.get("expansion_ratio", 3)),
                        num_layers=int(params.get("num_layers", 2)),
                        n_fft=int(params.get("n_fft", 4)), patch_num=None,
                        recon_mode="soft", detect_mode="freq_time_v2",
                        omega=float(params.get("omega", 10))).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params.get("learning_rate", 0.002)))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.99)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    report_progress("official fit call started", unit="epoch", completed=0, total=epochs, device=device, epoch=0, epochs=epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        for (data,) in progress_iter(loader, "official fit", unit="batch", total=len(loader), device=device, epoch=epoch, epochs=epochs):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
                loss, _, _ = model(data.to(device), subsequence_length=period)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        report_progress("official fit call started", unit="epoch", completed=epoch, total=epochs, device=device, epoch=epoch, epochs=epochs)
    report_progress("official fit call completed", unit="epoch", completed=epochs, total=epochs, device=device, epoch=epochs, epochs=epochs)

    def predict(data, inference_batch, step):
        data_windows, converter, extra = windows(data, period)
        predictions, reconstructions = [], []
        model.eval()
        batches = (TensorDataset(torch.from_numpy(data_windows[i:i + inference_batch]))
                   for i in range(0, len(data_windows), inference_batch))
        for (inputs,) in progress_iter(batches, step, unit="batch", total=(len(data_windows) + inference_batch - 1) // inference_batch, device=device):
            probability, reconstruction = model.predict(inputs.to(device))
            predictions.append(probability.cpu().numpy())
            reconstructions.append(reconstruction.cpu().numpy())
        return (converter.windows_to_sequence(np.concatenate(predictions))[extra:],
                converter.windows_to_sequence(np.concatenate(reconstructions))[extra:])

    report_progress("official calibration scoring started", device=device)
    train_probability, train_reconstruction = predict(train, 32, "official calibration")
    report_progress("official calibration scoring completed", device=device)
    report_progress("official score call started", device=device)
    probability, reconstruction = predict(test, 2 * batch_size, "official score")
    calculator = scoring.AnomalyScoreCalculator(mode="error", add_average=False,
                                                 average_window=min(period, len(test)))
    # The upstream score calculator has no callback API; this is one complete call.
    classification = calculator.calculate_anomaly_score(
        raw_train_data=np.zeros_like(train_probability), raw_test_data=np.zeros_like(probability),
        recon_train_data=train_probability, recon_test_data=probability).test_score_all
    residual = calculator.calculate_anomaly_score(
        raw_train_data=train, raw_test_data=test,
        recon_train_data=train_reconstruction, recon_test_data=reconstruction).test_score_all
    classification[:period] = 0
    residual[:period] = 0
    result = np.asarray((classification + residual) / 2, dtype=np.float64)
    report_progress("official score call completed", device=device)
    if result.shape != (len(test),) or not np.isfinite(result).all():
        raise ValueError("Official CoAD returned nonfinite or misaligned scores")
    return result
