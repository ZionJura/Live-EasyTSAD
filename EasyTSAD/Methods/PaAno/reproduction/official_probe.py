"""Thin deterministic bridge to the retained PaAno source."""
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import random
import sys
import tempfile


@contextmanager
def _official_modules(module):
    # model.py uses relative imports; train.py uses absolute utils imports.
    root = next((p for p in Path(module.__file__).resolve().parents
                 if (p / 'model.py').is_file() and (p / 'train.py').is_file()
                 and (p / 'utils/data_preprocess.py').is_file()), None)
    if root is None:
        raise ValueError('Bound module is not inside the retained PaAno tree')
    prefix = '_paano_official_probe'
    def managed(key):
        return (key == prefix or key.startswith(prefix + '.') or key == 'utils'
                or key.startswith('utils.'))
    saved = {k: v for k, v in sys.modules.items() if managed(k)}
    for key in saved:
        del sys.modules[key]
    try:
        spec = importlib.util.spec_from_file_location(
            prefix, root / '__init__.py', submodule_search_locations=[str(root)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[prefix] = package
        spec.loader.exec_module(package)
        from importlib import import_module
        sys.modules['utils'] = import_module(prefix + '.utils')
        util = import_module(prefix + '.utils.utils')
        sys.modules['utils.utils'] = util
        yield (import_module(prefix + '.model'), import_module(prefix + '.train'),
               import_module(prefix + '.utils.data_preprocess'), util,
               import_module(prefix + '.utils.evaluation'))
    finally:
        for key in list(sys.modules):
            if managed(key):
                del sys.modules[key]
        sys.modules.update(saved)


def score(module, probe):
    import numpy as np
    import torch

    params = probe.get('params') or {}
    length = int(params.get('patch_size', 96))
    # PaAno counts optimizer iterations, not epochs. Treat supplied epoch
    # aliases as upper bounds in iteration units for short controller probes.
    budgets = [int(params[k]) for k in ('num_iters', 'epochs', 'train_epochs', 'num_epochs')
               if k in params and params[k] is not None]
    iterations = min(budgets) if budgets else 100
    batch_size = int(params.get('batch_size', 512))
    seed = int(probe.get('seed', 42))
    use_revin = bool(params.get('use_revin', True))
    train = np.asarray(probe.get('train', probe['values']), dtype=np.float32)
    values = np.asarray(probe['values'], dtype=np.float32)
    if train.ndim == 1:
        train = train[:, None]
    if values.ndim == 1:
        values = values[:, None]
    if (train.ndim != 2 or values.ndim != 2 or train.shape[1] == 0
            or train.shape[1] != values.shape[1]
            or not np.isfinite(train).all() or not np.isfinite(values).all()):
        raise ValueError('Expected finite train/values with matching channels')
    if len(train) < length or length < 1 or iterations < 1 or batch_size < 1:
        raise ValueError('Invalid patch/training configuration')
    if len(values) == 0:
        return np.empty(0, dtype=np.float32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device('cpu')
    if not use_revin:
        mean = train.mean(axis=0, keepdims=True)
        std = train.std(axis=0, keepdims=True)
        std = np.where(std == 0.0, 1e-8, std)
        train, values = (train - mean) / std, (values - mean) / std
    full = np.concatenate([train, values], axis=0)
    with _official_modules(module) as (models, training, preprocessing, utils, evaluation):
        creator = preprocessing.PatchCreator(L=length, s=1, random_seed=seed)
        loader, queries, _ = creator.create_dataloaders(
            train, full, np.zeros(len(full), dtype=np.float32), batch_size=batch_size)
        # Upstream consumes a shuffled batch before initializing the model.
        batch, _ = next(iter(loader))
        model_options = {k: params[k] for k in
                         ('layers', 'kss', 'projection_dim', 'revin_affine',
                          'revin_eps', 'revin_min_sigma') if k in params}
        model = models.PatchEncoder(in_channels=batch.shape[1], use_revin=use_revin,
                                    **model_options).to(device)
        # The official trainer writes a fixed checkpoint; isolate that side effect.
        previous_cwd = os.getcwd()
        with tempfile.TemporaryDirectory(prefix='paano-official-') as scratch:
            try:
                os.chdir(scratch)
                training.train_model(
                    model, loader, preprocessing.preprocess_to_patches(train, length, 1),
                    device, num_iter=iterations, pretext_step=length,
                    lr=float(params.get('lr', 1e-4)), see_loss=False)
            finally:
                os.chdir(previous_cwd)
        memory, _ = utils.create_memory_bank(
            model, loader, device, num_cores=float(params.get('memory_fraction', 0.1)))
        patch_scores = evaluation.calculate_anomaly_scores(
            model, queries, memory, device, top_k=int(params.get('top_k', 3)))
        points = evaluation.distribute_patch_scores_to_points(patch_scores, length, len(full))
    result = np.asarray(points[len(train):], dtype=np.float32)
    if result.shape != (len(values),) or not np.isfinite(result).all():
        raise ValueError('Official PaAno returned invalid aligned scores')
    return result
