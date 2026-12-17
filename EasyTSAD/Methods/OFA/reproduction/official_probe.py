"""Bridge a supplied OFA model module to the existing EasyTSAD adapter."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import toml


def score(module, probe):
    """Train the supplied model on the probe and return aligned test scores."""
    adapter = import_module("EasyTSAD.Methods.OFA.OFA")
    config_path = Path(__file__).resolve().parents[1] / "config.toml"
    params = dict(toml.load(str(config_path))["Model_Params"]["Default"])
    params.update(probe.get("params", {}))
    train = np.asarray(probe["train"], dtype=np.float32).reshape(-1)
    values = np.asarray(probe["values"], dtype=np.float32).reshape(-1)
    valid = np.asarray(probe.get("valid", train), dtype=np.float32).reshape(-1)
    data = SimpleNamespace(train=train, valid=valid, test=values)

    original_model = adapter.Model
    try:
        adapter.Model = module.Model
        torch.manual_seed(int(probe.get("seed", 0)))
        method = adapter.OFA(params)
        method.train_valid_phase(data)
        method.test_phase(data)
        scores = np.asarray(method.anomaly_score(), dtype=float).reshape(-1)
    finally:
        adapter.Model = original_model

    if scores.size == 0 or scores.size > values.size:
        raise ValueError("OFA probe returned an invalid number of scores")
    return np.pad(scores, (values.size - scores.size, 0), mode="edge")
