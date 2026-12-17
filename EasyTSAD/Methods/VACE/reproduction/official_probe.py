"""Run the retained VACE pipeline on the controller's in-memory series."""
import importlib.util
from pathlib import Path
import random
import sys

import numpy as np
import torch


def _official_main(module):
    if all(hasattr(module, name) for name in ('PatchCreator', 'train_model', 'ENCODER_REGISTRY')):
        return module
    # The scheduler can bind an alphabetically earlier upstream helper instead
    # of main.py. Resolve the entry point within that same retained source tree.
    root = Path(module.__file__).resolve().parent
    while not (root / 'main.py').is_file() or not (root / 'train.py').is_file():
        if root.parent == root:
            raise ImportError('cannot locate retained VACE upstream entry point')
        root = root.parent
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('_vace_official_main', root / 'main.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    return official


def score(module, probe):
    official = _official_main(module)
    train = np.asarray(probe.get('train', probe['values']), dtype=np.float32)
    values = np.asarray(probe['values'], dtype=np.float32)
    if train.ndim == 1:
        train = train[:, None]
    if values.ndim == 1:
        values = values[:, None]
    if train.ndim != 2 or values.ndim != 2 or train.shape[1] == 0 or train.shape[1] != values.shape[1]:
        raise ValueError('VACE expects time-by-channel arrays with matching channels')

    # These are the official full_model.yaml settings, also used by the adapter.
    patch_size, batch_size, seed, delta = 96, 512, 2027, 48
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    creator = official.PatchCreator(L=patch_size, s=1, random_seed=seed)
    train_loader, _, _ = creator.create_dataloaders(train, train, np.zeros(len(train)), batch_size=batch_size)
    _, test_loader, _ = creator.create_dataloaders(train, values, np.zeros(len(values)), batch_size=batch_size)
    xb, _ = next(iter(train_loader))
    model = official.ENCODER_REGISTRY['PatchChannelEncoder'](
        in_channels=xb.shape[1], use_revin=True, channel_expansion=8, use_bn=True
    ).to(device)
    official.train_model(model, train_loader, official.preprocess_to_patches(train, patch_size, 1),
                         device, num_iter=20, pretext_step=patch_size, lr=1e-4,
                         pretext_fraction=1.0)
    mahal = official.fit_mahalanobis(model, train_loader, device, reg=1e-6, mode='full')
    positional = official.calculate_anomaly_scores_mahalanobis(model, test_loader, mahal, device)
    embeddings = official.collect_ordered_embeddings(model, train_loader, device)
    bank = official.build_velocity_bank(embeddings, delta=delta, num_cores=0.1)
    velocity = official.calculate_anomaly_scores_velocity(model, test_loader, bank, device, delta=delta, top_k=3)

    # Match the normalization and combination in upstream main.py.
    def minmax(scores):
        a = np.array(scores, dtype=np.float32)
        lo, hi = a.min(), a.max()
        return a if hi == lo else (a - lo) / (hi - lo)

    combined = (minmax(positional) * (1.0 + minmax(velocity))).tolist()
    return official.distribute_patch_scores_to_points(combined, patch_size=patch_size, num_points=len(values)).astype(np.float32)
