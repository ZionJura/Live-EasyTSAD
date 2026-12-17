"""Bridge to retained official CutAddPaste; no EasyTSAD method imports.

Bind an import-safe retained entry (models/CutAddPaste/network/model.py).
The CLI cutAddPaste.py parses argv and loads datasets before score is called.
This bridge uses the official IOps profile and its normalization. It bypasses
CLI evaluation and the broken/test-dependent validation split, retaining all
training windows and chronological test windows. Repeating window scores and
extending the last score are EasyTSAD alignment conventions.
"""
import importlib
import importlib.util
from pathlib import Path
import random
import sys


def _load(root, relative, name):
    spec = importlib.util.spec_from_file_location(name, root / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(module, probe):
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    # Resolve exclusively against the source bound by the controller, including
    # when it has copied the official tree into an audit snapshot.
    entry = Path(module.__file__).resolve(strict=True)
    root = next((p for p in entry.parents
                 if (p / 'conf/cut_add_paste/IOpsCompetition_Configs.py').is_file()
                 and (p / 'models/CutAddPaste/trainer/trainer.py').is_file()), None)
    if root is None:
        raise ValueError('Bound module is not inside a retained CutAddPaste source tree')

    def array(value):
        x = np.asarray(value, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError('Probe requires finite time-major (T,C) arrays')
        return x

    train = array(probe.get('train', probe['values']))
    values = array(probe['values'])
    if train.shape[1] != values.shape[1]:
        raise ValueError('Train and values channel counts differ')
    config = _load(root, 'conf/cut_add_paste/IOpsCompetition_Configs.py',
                   '_cap_official_config').Config()
    config.input_channels = config.dim = train.shape[1]
    if min(len(train), len(values)) < config.window_size:
        raise ValueError('Probe series is shorter than the official window_size')

    # Official CLI default --seed=4, also the reproduced default. The controller
    # seed generates the supplied arrays; do not regenerate or perturb them.
    seed = 4
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cpu')

    old_path = sys.path[:]
    sys.path.insert(0, str(root))
    try:
        # Import real retained dependencies without executing the CLI. Trainer's
        # absolute models imports resolve to this official tree in the child.
        trainer = importlib.import_module('models.CutAddPaste.trainer.trainer')
        if not Path(trainer.__file__).resolve().is_relative_to(root):
            raise ValueError('Official trainer import resolved outside the bound source')
        preprocessing = _load(root, 'dataloader/data_preprocessing.py', '_cap_official_preprocessing')
        windows = _load(root, 'utils/ad_utils.py', '_cap_official_windows').subsequences
        augment = _load(root, 'dataloader/generate_negative.py', '_cap_official_augmentation').cut_add_paste_outlier
        network = (module if entry == root / 'models/CutAddPaste/network/model.py'
                   else _load(root, 'models/CutAddPaste/network/model.py', '_cap_official_network'))

        # Invoke the actual IOps preprocessing on supplied arrays. Synthetic zero
        # labels are the probe contract, not evaluation labels; no labels from
        # the test sequence participate in fitting or selection.
        frame = pd.DataFrame(np.concatenate((train, values), axis=0))
        metadata = pd.DataFrame({'trainval': np.arange(len(frame)) < len(train),
                                 'anomaly': np.zeros(len(frame), dtype=int)})
        normalized_train, normalized_test, _, _ = preprocessing.other_datasets(frame, metadata)
        model = network.base_Model(config, device).to(device)
        train_x = windows(normalized_train, config.window_size, config.time_step)
        test_x = windows(normalized_test, config.window_size, config.time_step)
        train_y = np.zeros(len(train_x), dtype=np.int64)
        if config.rate:
            augmented = augment(train_x.copy(), config)
            count = int(config.rate * len(train_x))
            selected = random.sample(range(count), count)
            train_x = np.concatenate((train_x, augmented[selected]), axis=0)
            train_y = np.concatenate((train_y, np.ones(count, dtype=np.int64)))
        if len(train_x) < 2:
            raise ValueError('Official BatchNorm training requires at least two windows')

        def dataset(x, y):
            return TensorDataset(torch.from_numpy(x.transpose(0, 2, 1).copy()).float(),
                                 torch.from_numpy(y).long())

        batch_size = config.batch_size
        # Same declared interface accommodation as the reproduced adapter.
        if not config.drop_last and len(train_x) % batch_size == 1:
            batch_size += 1
        if not config.drop_last and len(train_x) % batch_size == 1:
            raise ValueError('Probe leaves a singleton official BatchNorm batch')
        if config.drop_last and len(train_x) < batch_size:
            raise ValueError('Official drop_last would discard all training windows')
        train_dl = DataLoader(dataset(train_x, train_y), batch_size=batch_size,
                              shuffle=True, drop_last=config.drop_last, num_workers=0)
        test_dl = DataLoader(dataset(test_x, np.zeros(len(test_x), dtype=np.int64)),
                             batch_size=config.batch_size, shuffle=False, num_workers=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr,
                                     betas=(config.beta1, config.beta2), weight_decay=config.weight)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')
        for epoch in range(1, config.num_epoch + 1):
            _, _, loss = trainer.model_train(model, optimizer, train_dl, config, device, epoch)
            scheduler.step(loss)
        _, scores, _ = trainer.model_evaluate(model, test_dl, config, device, config.num_epoch)
        q = np.asarray(scores, dtype=float)
        if q.shape != (len(test_x),) or not np.isfinite(q).all():
            raise ValueError('Official evaluator returned invalid window scores')
        aligned = np.repeat(q, config.time_step)
        return np.pad(aligned, (0, len(values) - len(aligned)), mode='edge')
    finally:
        sys.path[:] = old_path
