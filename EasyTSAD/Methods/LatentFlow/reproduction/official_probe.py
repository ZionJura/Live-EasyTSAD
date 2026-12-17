"""Bridge for the controller-bound upstream models/LatentFlow.py.

Inputs are the controller's already prepared train/test arrays. This tests the
retained model and experiment on that boundary; it does not establish fidelity
of the absent data/preprocess.py, metric packages, or three-run aggregation.
No reproduced method is imported. Training, reconstruction and raw scoring all
execute upstream/exp/exp.py unchanged. Only its data and metric I/O are bound.
"""
from contextlib import contextmanager
import ast
import importlib.util
from pathlib import Path
import sys
import tempfile
import types


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def _defaults(root):
    # Read literal argparse defaults without executing main.py or its CLI.
    result = {}
    tree = ast.parse((root / "main.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        flag = ast.literal_eval(node.args[0])
        for kw in node.keywords:
            if kw.arg == "default":
                result[flag.removeprefix("--")] = ast.literal_eval(kw.value)
    return result


@contextmanager
def _imports(root, model_module, data, capture):
    # Restore generic upstream import names even when imports/training fail.
    prefixes = ("data", "models", "utils", "_latentflow_official_exp")
    def owned(name):
        return any(name == p or name.startswith(p + ".") for p in prefixes)
    previous = {k: v for k, v in sys.modules.items() if owned(k)}
    for name in list(previous):
        del sys.modules[name]
    try:
        for name in ("data", "models", "utils"):
            package = types.ModuleType(name)
            package.__path__ = [str(root / name)]
            sys.modules[name] = package
        sys.modules["models"].LatentFlow = model_module
        sys.modules["models.LatentFlow"] = model_module
        _load("data.dataset", root / "data/dataset.py")
        _load("utils.tools", root / "utils/tools.py")
        _load("utils.earlystop", root / "utils/earlystop.py")
        preprocess = types.ModuleType("data.preprocess")
        # The retained snapshot lacks this file. Bind prepared arrays explicitly;
        # never pretend this hook implements the missing official preprocessing.
        preprocess.getData = lambda **kwargs: data
        sys.modules["data.preprocess"] = preprocess
        metrics = types.ModuleType("utils.vus_evaluate")
        metrics.evaluate = capture
        sys.modules["utils.vus_evaluate"] = metrics
        yield _load("_latentflow_official_exp", root / "exp/exp.py")
    finally:
        for name in list(sys.modules):
            if owned(name):
                del sys.modules[name]
        sys.modules.update(previous)


def score(module, probe):
    """Return length-T scores from official Exp.train() and Exp.test().

    Requires finite [T,C] arrays with C>=2 and at least one full window.
    A one-dimensional probe is rejected: synthesizing channels would change the
    supplied data and upstream's singleton sparse graph is undefined.
    """
    import numpy as np
    import torch
    import torch.multiprocessing as mp
    import random

    entry = Path(module.__file__).resolve()
    root = entry.parent.parent
    if entry.name != "LatentFlow.py" or entry.parent.name != "models" or not hasattr(module, "Model"):
        raise ValueError("Bind the retained upstream/models/LatentFlow.py module")

    def array(value, name):
        out = np.asarray(value, dtype=np.float32)
        if out.ndim != 2 or out.shape[1] < 2 or not np.isfinite(out).all():
            raise ValueError(name + " must be finite [T,C] with C >= 2")
        return np.ascontiguousarray(out)

    values = array(probe["values"], "values")
    train = array(probe.get("train", probe["values"]), "train")
    if train.shape[1] != values.shape[1]:
        raise ValueError("train and values channel counts differ")
    config = _defaults(root)
    seed = int(probe.get("seed", config["random_seed"]))
    config.update(random_seed=seed, save_model=True, use_multi_gpu=0,
                  use_gpu=int(torch.cuda.is_available()))
    window = int(config["window_size"])
    if min(len(train), len(values)) < window:
        raise ValueError("train and values each need at least window_size points")
    # Adapter boundary: contiguous train_rate split, with a documented short
    # validation fallback. This is not a reconstruction of missing getData.
    split = min(max(int(len(train) * config["train_rate"]), window), len(train))
    fit, valid = train[:split], train[split:]
    if len(valid) < window:
        valid = fit
    data = {}
    for prefix, items in (("train", fit), ("valid", valid), ("init", train), ("test", values)):
        data[prefix + "_data"] = items
        data[prefix + "_stable"] = items
        data[prefix + "_label"] = np.zeros((len(items), 1), dtype=np.int8)
    captured = []

    def capture(init_score, test_score, **kwargs):
        # Exp.test has already computed raw scores. No evaluation or thresholds
        # enter the returned trace; labels are only required by its I/O contract.
        captured.append(np.asarray(test_score, dtype=np.float64).copy())
        return {"probe_raw_scores_captured": True}

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    previous_start = mp.get_start_method(allow_none=True)
    try:
        with tempfile.TemporaryDirectory(prefix="latentflow_official_probe_") as tmp:
            config.update(model_dir=tmp, data_dir=tmp)
            with _imports(root, module, data, capture) as official:
                experiment = official.Exp(types.SimpleNamespace(**config))
                experiment.train()
                experiment.test()
    finally:
        mp.set_start_method(previous_start, force=True)
    if len(captured) != 1:
        raise RuntimeError("Official test did not emit exactly one score vector")
    raw = captured[0].reshape(-1)
    if raw.size != len(values) - window + 1 or not np.isfinite(raw).all():
        raise ValueError("Official score vector has invalid length or nonfinite values")
    # Official windows end at indices W-1..T-1. Match the adapter's documented
    # prefix extension; these W-1 positions have no official window prediction.
    return np.concatenate((np.full(window - 1, raw[0]), raw))
