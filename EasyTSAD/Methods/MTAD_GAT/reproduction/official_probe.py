"""Deterministic audit bridge for the retained MTAD-GAT implementation.

The bound module supplies the network; upstream owns training and scoring.
The initial lookback fill follows the EasyTSAD alignment convention.
"""


def score(module, probe):
    import numpy as np
    import torch
    from args import get_parser
    from utils import normalize_data, SlidingWindowDataset, create_data_loaders
    from training import Trainer
    from prediction import Predictor

    args = get_parser().parse_args([])
    train = np.asarray(probe.get('train', probe['values']), dtype=np.float32)
    values = np.asarray(probe['values'], dtype=np.float32)
    if train.ndim == 1:
        train = train[:, None]
    if values.ndim == 1:
        values = values[:, None]
    if train.ndim != 2 or values.ndim != 2 or train.shape[1] != values.shape[1]:
        raise ValueError('train and values must have matching channel dimensions')
    if len(train) <= args.lookback or len(values) <= args.lookback:
        raise ValueError('train and values must exceed the lookback')
    if np.isinf(train).any() or np.isinf(values).any():
        raise ValueError('inputs must not contain infinity')
    train = np.nan_to_num(train, nan=0.0)
    values = np.nan_to_num(values, nan=0.0)
    if args.normalize:
        train, scaler = normalize_data(train)
        values, _ = normalize_data(values, scaler)
    train = torch.from_numpy(np.ascontiguousarray(train, dtype=np.float32))
    values = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    n_features = train.shape[1]
    dataset = SlidingWindowDataset(train, args.lookback, None)
    train_loader, val_loader, _ = create_data_loaders(
        dataset, args.bs, args.val_split, args.shuffle_dataset)
    if val_loader is not None and len(val_loader) == 0:
        val_loader = None
    model = module.MTAD_GAT(
        n_features, args.lookback, n_features, kernel_size=args.kernel_size,
        use_gatv2=args.use_gatv2, feat_gat_embed_dim=args.feat_gat_embed_dim,
        time_gat_embed_dim=args.time_gat_embed_dim, gru_n_layers=args.gru_n_layers,
        gru_hid_dim=args.gru_hid_dim, forecast_n_layers=args.fc_n_layers,
        forecast_hid_dim=args.fc_hid_dim, recon_n_layers=args.recon_n_layers,
        recon_hid_dim=args.recon_hid_dim, dropout=args.dropout, alpha=args.alpha)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.init_lr)
    trainer = Trainer(model, optimizer, args.lookback, n_features,
                      n_epochs=args.epochs, batch_size=args.bs, init_lr=args.init_lr,
                      use_cuda=False, log_tensorboard=False)
    # The upstream trainer saves the current final model; no checkpoint is needed
    # for an in-memory probe, and avoiding it keeps the bridge side-effect free.
    trainer.save = lambda *args, **kwargs: None
    trainer.fit(train_loader, val_loader)
    pred_args = {'dataset': args.dataset, 'target_dims': None,
                 'scale_scores': args.scale_scores, 'q': args.q, 'level': args.level,
                 'dynamic_pot': args.dynamic_pot, 'use_mov_av': args.use_mov_av,
                 'gamma': args.gamma, 'reg_level': 0, 'save_path': ''}
    predictor = Predictor(model, args.lookback, n_features, pred_args)
    predictor.use_cuda = False
    scores = predictor.get_score(values)['A_Score_Global'].to_numpy()
    if args.use_mov_av:
        import pandas as pd
        scores = pd.Series(scores).ewm(span=int(256 * args.lookback * 0.05)).mean().to_numpy()
    return np.concatenate((np.full(args.lookback, scores[0]), scores))
