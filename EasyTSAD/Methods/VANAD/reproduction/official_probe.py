"""Run the retained solver on a TAB-style in-memory probe.

The final incomplete test interval uses the adapter's extra last full window;
only its previously uncovered tail is returned. Upstream itself drops that tail.
The controller must bind upstream/data_factory/TAB_dataset.py as ``module``.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import random
import sys

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader


def score(module, probe):
    if not hasattr(module, 'TABDatasetNF'):
        raise ValueError('VANAD probe requires the bound upstream data_factory/TAB_dataset.py')
    upstream = Path(module.__file__).resolve().parent.parent
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from solver.vanad_sovler import VANAD_sovler
    from vanad.vanad_model import VANAD
    from vanad.rec_model import MAE_ARCH

    def array(value):
        value = np.asarray(value, dtype=np.float64)
        if value.ndim == 1:
            value = value[:, None]
        if value.ndim != 2 or not value.size or not np.isfinite(value).all():
            raise ValueError('probe arrays must be nonempty finite [time, channels] arrays')
        return value

    train = array(probe.get('train', probe['values']))
    values = array(probe['values'])
    p = SimpleNamespace(arch='mae_base', finetune_type='none', seq_len=196,
        periodicity=1, image_method='multi_var', image_mask='complementary',
        denormalize=True, use_nf=True, n_blocks=5, hidden_size=64, n_hidden=1,
        cond_label_size=0, activation='tanh', batch_norm=False, lambda_nf=0.01,
        lambda_rec=1.0, batch_size=128, epochs=5, lr=0.001, use_ddp=False,
        anormly_ratio=1, load_ckpt=False, num_vars=train.shape[1],
        n_sensor=train.shape[1], input_size=train.shape[1], ckpt_dir='')
    if train.shape[1] != values.shape[1] or min(len(train), len(values)) < p.seq_len:
        raise ValueError('matching channel counts and complete train/test windows are required')
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    scaler = StandardScaler().fit(train)
    train = scaler.transform(train).astype(np.float32)
    values = scaler.transform(values).astype(np.float32)
    remainder = len(values) % p.seq_len
    test = values[:len(values) - remainder] if remainder else values
    if remainder:
        test = np.concatenate((test, values[-p.seq_len:]), axis=0)

    def loader(data, mode, step):
        dataset = module.TABDatasetNF.__new__(module.TABDatasetNF)
        dataset.mode, dataset.seq_len, dataset.step = mode, p.seq_len, step
        dataset.test_labels = np.zeros(len(data), dtype=np.float32)
        setattr(dataset, mode, data)
        return DataLoader(dataset, batch_size=p.batch_size, shuffle=False, num_workers=0)

    solver = VANAD_sovler.__new__(VANAD_sovler)
    solver.config, solver.device = p, torch.device('cpu')
    solver.train_loader = loader(train, 'train', 10)
    solver.test_loader = loader(test, 'test', p.seq_len)
    solver.cri = torch.nn.MSELoss()
    solver.weight_file = 'unused-{epochs}'
    checkpoint = upstream.parent / 'runtime' / 'checkpoints' / MAE_ARCH[p.arch][1]
    if not checkpoint.is_file():
        raise FileNotFoundError('Official pretrained MAE checkpoint missing: ' + str(checkpoint))
    solver.model = VANAD(p)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    solver.model.vanad.vision_model.load_state_dict(state['model'], strict=True)
    solver.nf_optimizer = torch.optim.Adam(solver.model.parameters(), lr=p.lr)
    # The solver saves its final state; the same in-memory model is used for test.
    with patch.object(torch, 'save', lambda *args, **kwargs: None):
        solver.nf_train()
    solver.model.load_weights = lambda path: None
    captured = []
    solver.evaluate = lambda gt, pred, loss, threshold: captured.append(loss)
    solver.nf_test()
    result = captured[0]
    if remainder:
        result = np.concatenate((result[:-p.seq_len], result[-remainder:]))
    return result
