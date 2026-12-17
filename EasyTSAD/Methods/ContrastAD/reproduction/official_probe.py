"""Controller bridge to the retained ContrastAD experiment runner."""

import io
import random
from unittest.mock import patch

import numpy as np
import torch


def _series(value):
    data = np.asarray(value, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError("ContrastAD probe input must be finite [time, channels] data")
    return data


def score(module, probe):
    train = _series(probe.get("train", probe["values"]))
    values = _series(probe["values"])
    if train.shape[1] != values.shape[1]:
        raise ValueError("ContrastAD probe channel counts differ")
    if not len(values):
        return np.empty(0, dtype=float)

    # main.py uses the first combination of its UCR and shared model grids.
    config = {key: options[0] for key, options in
              {**module.config["ucr"], **module.config["model"]}.items()}
    config["input_size"] = train.shape[1]
    seed = int(probe.get("seed", config["seed"]))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    window, batch = config["window_size"], config["batch_size"]
    count = len(train) // window
    validation = int(config["val_percentage"] * count)
    if validation < batch or count - validation < batch:
        raise ValueError("ContrastAD official training needs a full training and validation batch: "
                         f"{count} windows, {validation} validation windows, batch size {batch}")

    runner = module.Experiment_runner("", config, 0, verbose=False)
    # The official training loop writes details each epoch; keep those bytes in memory.
    original_open = open
    def probe_open(path, mode="r", *args, **kwargs):
        if str(path) == "/training_details.pkl" and mode == "wb":
            return io.BytesIO()
        return original_open(path, mode, *args, **kwargs)

    runner._save_checkpoint = lambda model: None
    runner.loss_plot = lambda training_loss, validation_loss: None
    with patch("builtins.open", probe_open), patch("os.path.exists", return_value=False):
        model = runner.train(train)
    if model is None:
        raise ValueError("ContrastAD official runner returned no trained model")

    # Pad only the final partial window and final full-batch group, as specified
    # in adapter.yaml. Scores remain those returned by the official runner.
    windows = (len(values) + window - 1) // window
    total_windows = ((windows + batch - 1) // batch) * batch
    tail = np.repeat(values[-1:], windows * window - len(values), axis=0)
    padded = np.concatenate((values, tail), axis=0)
    if total_windows > windows:
        padded = np.concatenate((padded, np.tile(padded[-window:],
                                  (total_windows - windows, 1))), axis=0)
    model.eval()
    with torch.no_grad():
        result, _, _, _ = runner.predict(padded, model, np.zeros(total_windows))
    window_scores = np.asarray(result, dtype=float)[:windows]
    if len(window_scores) != windows or not np.isfinite(window_scores).all():
        raise ValueError("ContrastAD official runner returned invalid scores")
    return np.repeat(window_scores, window)[:len(values)]
