"""EasyTSAD adapter for the official SAR76 model.

The training policy follows the upstream SMD datamodule: the first 80% of
train is scaled and windowed, and independently sampled training windows are
used for fitting and calibration. Pooled series are concatenated in input
order before windowing, as in that datamodule.
"""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, random_split

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.src.models.components.sar76 import SAR76


class _Windows(Dataset):
    def __init__(self, values, window_size):
        self.values = np.asarray(values, dtype=np.float32)
        self.window_size = window_size

    def __len__(self):
        return len(self.values)

    def __getitem__(self, idx):
        start = max(0, idx - self.window_size + 1)
        window = self.values[start:idx + 1]
        if len(window) < self.window_size:
            window = np.concatenate((np.repeat(self.values[:1], self.window_size - len(window), axis=0), window))
        return torch.from_numpy(window)


def _matrix(values):
    result = np.asarray(values, dtype=np.float32)
    if result.ndim == 1:
        result = result[:, None]
    if result.ndim != 2 or not len(result) or not result.shape[1]:
        raise ValueError('SARAD requires a nonempty time-by-feature array')
    if not np.isfinite(result).all():
        raise ValueError('SARAD requires finite numeric inputs')
    return result


class SARAD(BaseMethod):
    def __init__(self, params):
        self.params = params
        self.window_size = int(params.get('window_size', 100))
        self.batch_size = int(params.get('batch_size', 128))
        self.epochs = int(params.get('max_epochs', 3))
        self.sampling = float(params.get('sampling', 1.0))
        self.device = torch.device(params.get('device', 'cuda:0' if torch.cuda.is_available() else 'cpu'))
        if self.window_size < 2 or self.window_size % 2 or int(params.get('num_patches', 2)) != 2:
            raise ValueError('SARAD requires an even window_size and two patches')
        if self.batch_size < 1 or self.epochs < 1 or not 0 < self.sampling <= 1:
            raise ValueError('Invalid SARAD batch size, epoch count, or sampling fraction')
        if int(params.get('stride', 1)) != 1:
            raise ValueError('SARAD only supports the upstream stride of one')
        self.model = None
        self.score = None

    def train_valid_phase(self, tsTrain):
        self._fit([tsTrain.train])

    def train_valid_phase_all_in_one(self, tsTrains):
        self._fit([data.train for data in tsTrains.values()])

    def _fit(self, series):
        arrays = [_matrix(x) for x in series]
        if not arrays or len({x.shape[1] for x in arrays}) != 1:
            raise ValueError('SARAD needs training series with matching feature counts')
        parts = [x[:int(len(x) * 0.8)] for x in arrays]
        if any(len(x) == 0 for x in parts):
            raise ValueError('SARAD needs at least two training observations per series')
        train = np.concatenate(parts, axis=0)
        self.scaler = StandardScaler()
        report_progress('fit scaler', device=self.device)
        train = self.scaler.fit_transform(train).astype(np.float32)
        report_progress('fit scaler complete', device=self.device)
        dataset = _Windows(train, self.window_size)

        def subset():
            if self.sampling == 1:
                return dataset
            return random_split(dataset, [self.sampling, 1 - self.sampling])[0]

        train_set, val_set = subset(), subset()
        if not len(train_set) or not len(val_set):
            raise ValueError('SARAD sampling produced an empty training or calibration set')
        loader_args = dict(batch_size=self.batch_size, shuffle=False,
                           num_workers=int(self.params.get('num_workers', 0)),
                           pin_memory=bool(self.params.get('pin_memory', False)))
        train_loader = DataLoader(train_set, **loader_args)
        val_loader = DataLoader(val_set, **loader_args)
        p = self.params
        self.model = SAR76(train.shape[1], self.window_size, int(p.get('model_size', 512)),
                           int(p.get('num_layers', 3)), int(p.get('num_heads', 8)), 2,
                           int(p.get('detector_size', 64)), float(p.get('dropout', 0.1)),
                           bool(p.get('is_diagnoal_masked', False))).to(self.device)
        torch.set_float32_matmul_precision('medium')
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(p.get('learning_rate', 0.0007)))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(p.get('scheduler_step_size', 1)),
                                                   gamma=float(p.get('scheduler_gamma', 0.5)))
        weight = float(p.get('detec_weight', 100.0))
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch in progress_iter(train_loader, 'train', unit='batch', total=len(train_loader),
                                       device=self.device, epoch=epoch, epochs=self.epochs):
                batch = batch.to(self.device)
                optimizer.zero_grad()
                recon, detec = self._losses(batch)
                (recon.mean() + weight * detec.mean()).backward()
                optimizer.step()
            self.model.eval()
            recon_values, detec_values = [], []
            with torch.no_grad():
                for batch in progress_iter(val_loader, 'calibrate', unit='batch', total=len(val_loader),
                                           device=self.device, epoch=epoch, epochs=self.epochs):
                    recon, detec = self._losses(batch.to(self.device))
                    recon_values.append(recon.cpu().numpy())
                    detec_values.append(detec.cpu().numpy())
            recon_values, detec_values = np.concatenate(recon_values), np.concatenate(detec_values)
            self.model.recon_avg.copy_(torch.as_tensor(recon_values.mean(), device=self.device))
            self.model.recon_std.copy_(torch.as_tensor(recon_values.std(), device=self.device))
            self.model.detec_avg.copy_(torch.as_tensor(detec_values.mean(), device=self.device))
            self.model.detec_std.copy_(torch.as_tensor(detec_values.std(), device=self.device))
            scheduler.step()

    def _losses(self, batch):
        x_hat, _, q, q_bar = self.model(batch)
        return (x_hat - batch).square().mean(dim=(1, 2)), (q - q_bar).square().mean(dim=(1, 2))

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('SARAD must be trained before scoring')
        values = _matrix(tsData.test)
        if values.shape[1] != self.scaler.n_features_in_:
            raise ValueError('SARAD test feature count differs from training')
        report_progress('transform test data', device=self.device)
        values = self.scaler.transform(values).astype(np.float32)
        report_progress('transform test data complete', device=self.device)
        loader = DataLoader(_Windows(values, self.window_size), batch_size=self.window_size,
                            shuffle=False, num_workers=int(self.params.get('num_workers', 0)),
                            pin_memory=bool(self.params.get('pin_memory', False)))
        self.model.eval()
        scores = []
        with torch.no_grad():
            for batch in progress_iter(loader, 'score', unit='batch', total=len(loader), device=self.device):
                recon, detec = self._losses(batch.to(self.device))
                score = (recon - self.model.recon_avg) / self.model.recon_std + (detec - self.model.detec_avg) / self.model.detec_std
                scores.append(score.cpu().numpy())
        self.score = np.concatenate(scores)

    def anomaly_score(self):
        return self.score
