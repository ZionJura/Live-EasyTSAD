"""Run the retained official SAR76 implementation on an audit probe.

The controller binds ``module`` to a Python file retained in ``upstream``.
This bridge resolves the official package relative to that bound file and keeps
all model and training behavior in the retained source.
"""
from functools import partial
from pathlib import Path
import sys


def score(module, probe):
    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader
    from lightning.pytorch import Trainer
    from EasyTSAD.Runtime.Progress import progress_iter, report_progress

    source = Path(module.__file__).resolve()
    upstream = next((path for path in source.parents if path.name == 'upstream'), None)
    if upstream is None:
        raise ValueError('bound official source is not inside upstream')
    sys.path.insert(0, str(upstream))
    from src.data.smd_datamodule import SMDBaseDataset
    from src.models.components.sar76 import SAR76
    from src.models.sar76_module import SAR76Module

    def matrix(data):
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or not data.shape[0] or not data.shape[1] or not np.isfinite(data).all():
            raise ValueError('probe data must be a nonempty finite time-by-feature matrix')
        return data

    train = matrix(probe.get('train', probe['values']))
    values = matrix(probe['values'])
    if train.shape[1] != values.shape[1]:
        raise ValueError('probe train and values feature counts differ')
    train = train[:int(len(train) * 0.8)]
    if not len(train):
        raise ValueError('probe training split is empty')

    report_progress('official fit scaler', unit='call')
    scaler = StandardScaler()
    train = scaler.fit_transform(train).astype(np.float32)
    values = scaler.transform(values).astype(np.float32)
    report_progress('official fit scaler complete', unit='call')

    def dataset(data):
        return SMDBaseDataset(100, data, np.zeros(len(data), dtype=np.float32), False, False)

    train_loader = DataLoader(dataset(train), batch_size=128, shuffle=False, num_workers=0)
    val_loader = DataLoader(dataset(train), batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(dataset(values), batch_size=100, shuffle=False, num_workers=0)
    net = SAR76(train.shape[1], 100, 512, 3, 8, 2, 64, 0.1, False)
    model = SAR76Module(net=net, optimizer=partial(torch.optim.Adam, lr=0.0007),
                        scheduler=partial(torch.optim.lr_scheduler.StepLR, step_size=1, gamma=0.5),
                        compile=False, output_dir='.', dataset='SMD',
                        diver_weight=0.0, detec_weight=100.0, detec_scores=1.0)
    trainer = Trainer(accelerator='cpu', devices=1, min_epochs=1, max_epochs=3,
                      logger=False, enable_checkpointing=False, enable_progress_bar=False,
                      enable_model_summary=False, num_sanity_val_steps=0)
    report_progress('official fit begin', unit='call', epoch=0, epochs=3)
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    report_progress('official fit complete', unit='call', completed=1, total=1, epoch=3, epochs=3)

    model.eval()
    scores = []
    report_progress('official score begin', unit='batch', completed=0, total=len(test_loader))
    with torch.no_grad():
        for batch in progress_iter(test_loader, 'official score', unit='batch',
                                   total=len(test_loader)):
            scores.append(model.model_step(batch, mode='test')['scores'].cpu().numpy())
    report_progress('official score complete', unit='batch', completed=len(test_loader), total=len(test_loader))
    scores = np.concatenate(scores)
    if not np.isfinite(scores).all():
        raise ValueError('official SAR76 produced nonfinite scores; validation calibration standard deviation may be zero')
    return scores
