"""Probe bridge for the retained CST-GL forecaster and anomaly detector."""
import copy
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

from EasyTSAD.Runtime.Progress import progress_iter, report_progress


def _official(module):
    if all(hasattr(module, name) for name in ('stgnn', 'Trainer', 'anomaly_dd')):
        return module.stgnn, module.Trainer, module.anomaly_dd
    # Upstream files use script-local imports. Load them under a private package
    # and rewrite only those imports, leaving the retained algorithm intact.
    root = Path(__file__).resolve().parents[1] / 'upstream'
    package = '_cst_gl_official_probe'
    if package not in sys.modules:
        pkg = types.ModuleType(package)
        pkg.__path__ = [str(root)]
        sys.modules[package] = pkg
    replacements = {
        'mtcl': [('from layer import *', 'from .layer import *')],
        'stgnn': [('from layer import *', 'from .layer import *'),
                  ('from mtcl import graph_constructor', 'from .mtcl import graph_constructor')],
        'trainer': [('from stgnn import *', 'from .stgnn import *'),
                    ('import util', 'from . import util')],
        'anomaly_dd': [('import util', 'from . import util')],
    }
    for name in ('layer', 'util', 'mtcl', 'stgnn', 'trainer', 'anomaly_dd'):
        key = package + '.' + name
        if key in sys.modules:
            continue
        path = root / (name + '.py')
        source = path.read_text(encoding='utf-8')
        for old, new in replacements.get(name, ()):
            source = source.replace(old, new)
        loaded = types.ModuleType(key)
        loaded.__file__ = str(path)
        loaded.__package__ = package
        sys.modules[key] = loaded
        exec(compile(source, str(path), 'exec'), loaded.__dict__)
    return (sys.modules[package + '.stgnn'].stgnn,
            sys.modules[package + '.trainer'].Trainer,
            sys.modules[package + '.anomaly_dd'].anomaly_dd)


def score(module, probe):
    """Fit the official model on probe training data and score every test time."""
    train = np.asarray(probe['train'], dtype=np.float32)
    values = np.asarray(probe['values'], dtype=np.float32)
    if train.ndim != 2 or values.ndim != 2 or train.shape[1] != values.shape[1]:
        raise ValueError('train and values must have shape [time, channels] with matching channels')
    if not len(values) or not np.isfinite(train).all() or not np.isfinite(values).all():
        raise ValueError('probe data must be nonempty and finite')
    p = dict(probe.get('params', {}))
    p.update({k: v for k, v in probe.items() if k not in ('train', 'values', 'params')})
    w = int(p.get('seq_in_len', 5))
    batch = int(p.get('batch_size', 4))
    epochs = int(p.get('epochs', 20))
    c = train.shape[1]
    k = int(p.get('subgraph_size', 15))
    splits = int(p.get('num_split', 3))
    components = int(p.get('pca_compo', 10))
    boundary = int(len(train) * .7)
    if w < 1 or batch < 1 or epochs < 1 or k < 1 or k > c or splits < 1 or boundary <= w:
        raise ValueError('probe data or model configuration cannot form valid training partitions')
    splits = min(splits, c // k)
    if components < 1 or components > min(len(train) - boundary, c):
        raise ValueError('PCA components exceed validation samples or channel count')
    data = np.concatenate((train, values))
    def windows(start, stop):
        return np.stack([data[t-w:t].T for t in range(start, stop)])[:, None], data[start:stop]
    tx, ty = windows(w, boundary)
    vx, vy = windows(boundary, len(train))
    sx, sy = windows(len(train), len(data))
    scaling = bool(p.get('scaling_required', False))
    mean = float(tx.mean()) if scaling else 0.0
    std = float(tx.std()) if scaling else 1.0
    if std <= 0 or not np.isfinite(std):
        raise ValueError('invalid input scale')
    class Scaler:
        def inverse_transform(self, x):
            return x * std + mean
    scaler = Scaler()
    device = torch.device(p.get('device', 'cuda:0' if torch.cuda.is_available() else 'cpu'))
    seed = int(p.get('seed', 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    stgnn, Trainer, detector = _official(module)
    model = stgnn(p.get('gcn_true', True), p.get('buildA_true', True), int(p.get('gcn_depth', 2)), c, device,
        dropout=float(p.get('dropout', .1)), subgraph_size=k, node_dim=int(p.get('node_dim', 256)),
        dilation_exponential=int(p.get('dilation_exponential', 1)), conv_channels=int(p.get('conv_channels', 16)),
        residual_channels=int(p.get('residual_channels', 16)), skip_channels=int(p.get('skip_channels', 32)),
        end_channels=int(p.get('end_channels', 64)), seq_length=w, in_dim=1, out_dim=1,
        layers=int(p.get('layers', 2)), propalpha=float(p.get('propalpha', .1)),
        tanhalpha=float(p.get('tanhalpha', 20)), layer_norm_affline=True)
    engine = Trainer(model, float(p.get('learning_rate', .0003)), float(p.get('weight_decay', .0001)),
        p.get('clip', 10), int(p.get('step_size1', 2500)), 1, scaler, device, scaling)
    def batches(n, shuffle=False):
        ids = np.arange(n)
        pad = (-n) % batch
        if pad:
            ids = np.concatenate((ids, np.repeat(ids[-1], pad)))
        if shuffle:
            ids = np.random.permutation(ids)
        return [ids[i:i+batch] for i in range(0, len(ids), batch)]
    def tensors(x, y, ids):
        return (torch.as_tensor((x[ids]-mean)/std, dtype=torch.float32, device=device),
                torch.as_tensor(y[ids, :, None], dtype=torch.float32, device=device))
    best, best_loss = None, float('inf')
    step_size = int(p.get('step_size2', 100))
    if step_size < 1:
        raise ValueError('step_size2 must be positive')
    for epoch in range(1, epochs + 1):
        for iteration, ids in enumerate(progress_iter(batches(len(tx), True), 'probe train forecaster', unit='batch', device=device, epoch=epoch, epochs=epochs)):
            bx, by = tensors(tx, ty, ids)
            if iteration % step_size == 0:
                perm = np.random.permutation(c)
            size = c // splits
            for j in range(splits):
                nodes = torch.as_tensor(perm[j*size:(j+1)*size if j < splits-1 else c], device=device)
                engine.train(bx[:, :, nodes, :], by[:, nodes, :], nodes)
        losses = []
        with torch.no_grad():
            for ids in progress_iter(batches(len(vx)), 'probe validate forecaster', unit='batch', device=device, epoch=epoch, epochs=epochs):
                bx, by = tensors(vx, vy, ids)
                losses.append(engine.eval(bx, by)[0])
        loss = float(np.mean(losses))
        if np.isfinite(loss) and loss < best_loss:
            best_loss, best = loss, copy.deepcopy(engine.model.state_dict())
    if best is None:
        raise ValueError('no finite validation loss')
    engine.model.load_state_dict(best)
    def forecast(x, y, stage):
        results = []
        with torch.no_grad():
            for ids in progress_iter(batches(len(x)), stage, unit='batch', device=device):
                bx, _ = tensors(x, y, ids)
                out, _ = engine.pred(bx)
                out = out[:, 0, :, 0]
                if scaling:
                    out = scaler.inverse_transform(out)
                results.append(out.cpu().numpy())
        return np.concatenate(results)[:len(x)]
    tf = forecast(tx, ty, 'probe forecast training')
    vf = forecast(vx, vy, 'probe forecast validation')
    sf = forecast(sx, sy, 'probe forecast test')
    raw_window = p.get('normalization_window', 'train_plus_validation')
    window = len(ty) + len(vy) if raw_window is None or raw_window == 'train_plus_validation' else int(raw_window)
    error_batch = int(p.get('error_batch_size', 128))
    if window < 1 or window > len(ty) + len(vy) or error_batch < 1:
        raise ValueError('invalid error normalization window or batch size')
    # Upstream adds an empty batch when length is exactly divisible; another
    # positive batch size produces the same per-timestamp sliding normalization.
    if len(sy) % error_batch == 0:
        error_batch += 1
    scorer = detector(ty, vy, sy, tf, vf, sf, window_length=window, batch_size=error_batch)
    report_progress('start probe official anomaly scoring and PCA fit', device=device)
    result, _ = scorer.scorer(components)
    report_progress('complete probe official anomaly scoring and PCA fit', device=device)
    result = np.asarray(result, dtype=np.float64).reshape(-1)
    if len(result) != len(values) or not np.isfinite(result).all():
        raise ValueError('official scorer returned invalid or misaligned scores')
    return result
