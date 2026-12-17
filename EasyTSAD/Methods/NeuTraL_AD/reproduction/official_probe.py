"""Controller bridge to the retained official NeuTraL-AD sequence code."""
import copy
import importlib
import random
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from EasyTSAD.Runtime.Progress import progress_iter
from EasyTSAD.Methods.NeuTraL_AD.upstream import utils as upstream_utils
from EasyTSAD.Methods.NeuTraL_AD.upstream.models.Losses import DCL
from EasyTSAD.Methods.NeuTraL_AD.upstream.models.NeutralAD import SeqNeutralAD
from EasyTSAD.Methods.NeuTraL_AD.upstream.models.SeqNets import SeqNets


class _Windows(Dataset):
    def __init__(self, values, length):
        self.values, self.length = values, length

    def __len__(self):
        return len(self.values) - self.length + 1

    def __getitem__(self, index):
        window = self.values[index:index + self.length].T.copy()
        return torch.from_numpy(window), 0


class _ProgressLoader:
    def __init__(self, loader, epoch, epochs, device):
        self.loader, self.dataset = loader, loader.dataset
        self.epoch, self.epochs, self.device = epoch, epochs, device

    def __iter__(self):
        return iter(progress_iter(self.loader, 'probe_fit', unit='batch',
                                  device=self.device, epoch=self.epoch, epochs=self.epochs))


def _series(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not len(values) or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError('probe inputs must be nonempty finite [time, channels] arrays')
    return values


def score(module, probe):
    """Fit official sequence model on train and return point-aligned DCL scores."""
    train = _series(probe.get('train', probe['values']))
    values = _series(probe['values'])
    if train.shape[1] != values.shape[1]:
        raise ValueError('probe channel counts differ')
    params = dict(probe.get('params', {}))
    length = int(params.get('x_length', 51))
    epochs = int(params.get('training_epochs', 100))
    if length < 2 or epochs < 1 or len(train) < length:
        raise ValueError('probe needs a complete training window and positive epochs')
    seed = int(probe.get('seed', params.get('seed', 41)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = dict(x_length=length, latent_dim=64, enc_hdim=32, enc_nlayers=6,
                  num_trans=11, trans_nlayers=5, trans_type='mul', enc_bias=False,
                  batch_norm=False)
    config.update({key: params[key] for key in config if key in params})
    config['device'] = device
    windows = _Windows(train, length)
    batch_size = int(params.get('batch_size', max(1, len(windows) // 4)))
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    loader = DataLoader(windows, batch_size=batch_size, shuffle=params.get('shuffle', True),
                        drop_last=len(windows) > batch_size)
    model_cls = getattr(module, 'SeqNeutralAD', SeqNeutralAD)
    model = model_cls(SeqNets(), train.shape[1], config).to(device)
    loss = DCL(float(params.get('loss_temp', 0.1)))
    # The upstream trainer imports its own utils as a top-level module.
    with patch.dict('sys.modules', {'utils': upstream_utils}):
        trainer_module = importlib.import_module(
            'EasyTSAD.Methods.NeuTraL_AD.upstream.models.NeutralAD_trainer')
    trainer_cls = getattr(module, 'NeutralAD_trainer', trainer_module.NeutralAD_trainer)
    trainer = trainer_cls(model, loss, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params.get('learning_rate', 0.001)),
                                 weight_decay=float(params.get('l2', 0.00001)))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=int(params.get('scheduler_step_size', 100)),
        gamma=float(params.get('scheduler_gamma', 0.5)))
    best, best_state, stale = float('inf'), None, 0
    patience = int(params.get('patience', 100))
    for epoch in range(1, epochs + 1):
        train_loss = trainer._train(_ProgressLoader(loader, epoch, epochs, device), optimizer)
        scheduler.step()
        if epoch > 5:
            if train_loss <= best:
                best, stale = train_loss, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if stale >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    n = len(values)
    if n < length:
        values = np.concatenate((np.repeat(values[:1], length - n, axis=0), values))
    test_loader = DataLoader(_Windows(values, length), batch_size=batch_size, shuffle=False)
    model.eval()
    parts = []
    with torch.no_grad():
        for batch, _ in progress_iter(test_loader, 'probe_score', unit='batch', device=device):
            result = loss(model(batch), eval=True)
            if not torch.isfinite(result).all():
                raise FloatingPointError('non-finite official NeuTraL-AD score')
            parts.append(result.cpu().numpy())
    scores = np.concatenate(parts)
    if n < length:
        return np.repeat(scores[0], n)
    return np.concatenate((np.repeat(scores[0], length - 1), scores))
