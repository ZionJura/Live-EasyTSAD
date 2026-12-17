"""Bridge the bound upstream SLMR implementation to time-aligned scores."""
import sys
from unittest.mock import patch

import numpy as np
import torch
from EasyTSAD.Runtime.Progress import report_progress


def score(module, probe):
    # Upstream sibling modules use absolute imports and utils parses argv on import.
    if not hasattr(module, 'get_parser'):
        raise ValueError('SLMR bridge expects the bound upstream args.py')
    argv = sys.argv
    try:
        sys.argv = [argv[0]]
        import utils
        from training import Trainer
        from prediction import Predictor
        from se_in_gru_zhiqian import Res2NetBottleneck
        args = module.get_parser().parse_args([])
    finally:
        sys.argv = argv

    train = np.asarray(probe.get('train', probe['values']), dtype=np.float32)
    values = np.asarray(probe['values'], dtype=np.float32)
    if train.ndim != 2 or values.ndim != 2 or train.shape[1] != values.shape[1]:
        raise ValueError('SLMR requires matching time-by-channel train and values arrays')
    if train.shape[1] < 16 or min(len(train), len(values)) <= args.lookback:
        raise ValueError('SLMR requires at least 16 channels and sequences longer than lookback')
    if args.val_split and int(args.val_split * (len(train) - args.lookback)) == 0:
        raise ValueError('Official SLMR requires at least one validation window')
    if not torch.cuda.is_available():
        raise RuntimeError('Official SLMR model requires CUDA; the audit must expose a GPU')
    if args.normalize:
        report_progress('official normalization fit', unit='call', completed=0, total=1)
        train, scaler = utils.normalize_data(train)
        report_progress('official normalization fit', unit='call', completed=1, total=1)
        values, _ = utils.normalize_data(values, scaler)
    train = torch.from_numpy(train).float()
    values = torch.from_numpy(values).float()
    n_features = train.shape[1]
    dataset = utils.SlidingWindowDataset(train, args.lookback, None)
    train_loader, val_loader, _ = utils.create_data_loaders(
        dataset, args.bs, args.val_split, args.shuffle_dataset)
    model = Res2NetBottleneck(
        inplanes=n_features, planes=150, out_dim=n_features, window=args.lookback,
        gru_hid_dim=args.gru_hid_dim, gru_n_layers=args.gru_n_layers,
        fc_hid_dim=args.fc_hid_dim, fc_n_layers=args.fc_n_layers,
        recon_hid_dim=args.recon_hid_dim, recon_n_layers=args.recon_n_layers,
        downsample=True, dropout=args.dropout, stride=1, scales=5, groups=6,
        se=True, norm_layer=None)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.init_lr)
    trainer = Trainer(model, optimizer, args.lookback, n_features, None,
                      args.epochs, args.bs, args.init_lr, torch.nn.MSELoss(),
                      torch.nn.MSELoss(), True, '', '', 1, False, '')
    # The official checkpoint is always the last epoch; retain it in memory.
    trainer.save = lambda filename: None
    pred_args = {'dataset': 'SMD', 'target_dims': None,
                 'scale_scores': args.scale_scores, 'q': 0.001, 'level': 0.99,
                 'dynamic_pot': args.dynamic_pot, 'use_mov_av': args.use_mov_av,
                 'gamma': args.gamma, 'reg_level': 1, 'save_path': ''}
    predictor = Predictor(trainer.model, args.lookback, n_features, pred_args)
    # SEModule saves an unused attention array on every forward pass.
    with patch('numpy.save'):
        report_progress('official trainer fit', unit='call', completed=0, total=1, device='cuda')
        trainer.fit(train_loader, val_loader)
        report_progress('official trainer fit', unit='call', completed=1, total=1, device='cuda')
        report_progress('official predictor scoring', unit='call', completed=0, total=1, device='cuda')
        scores = predictor.get_score(values)['A_Score_Global'].to_numpy()
        report_progress('official predictor scoring', unit='call', completed=1, total=1, device='cuda')
    if args.use_mov_av:
        import pandas as pd
        scores = pd.Series(scores).ewm(span=int(256 * args.lookback * 0.05)).mean().to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Official SLMR produced nonfinite anomaly scores')
    return np.concatenate((np.full(args.lookback, scores[0]), scores))
