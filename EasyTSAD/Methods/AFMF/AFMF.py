"""EasyTSAD integration of AFMF's official RTNet forecasting backbone."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.models.RT.ConvBlock import ConvBlock
from .upstream.models.RT.embed import DataEmbedding
from .upstream.utils.tools import anomaly_adjustment


def _rtnet():
    # Upstream imports its modules as top-level `models`; resolve them locally.
    path = Path(__file__).parent / 'upstream/models/RT/model.py'
    source = path.read_text(encoding='utf-8')
    source = source.replace('from models.RT.ConvBlock import ConvBlock', '')
    source = source.replace('from models.RT.embed import DataEmbedding', '')
    namespace = {'__name__': __name__ + '._rtnet', 'ConvBlock': ConvBlock,
                 'DataEmbedding': DataEmbedding}
    exec(compile(source, str(path), 'exec'), namespace)
    return namespace['RF']


def _series(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError('AFMF expects [time] or [time, channels] input')
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


class _Windows(Dataset):
    def __init__(self, values, window):
        self.values = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
        self.window = window

    def __len__(self):
        return max(0, len(self.values) - self.window + 1)

    def __getitem__(self, index):
        return self.values[index:index + self.window]


class AFMF(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.params = params
        if params.get('model', 'RTNet') != 'RTNet':
            raise ValueError('AFMF adapter supports the selected RTNet backbone')
        self.window = int(params.get('input_len', 720))
        self.batch_size = int(params.get('batch_size', 128))
        self.epochs = int(params.get('train_epochs', 10))
        self.patience = int(params.get('patience', 3))
        self.drop = int(params.get('drop', 0))
        if min(self.window, self.batch_size, self.epochs, self.patience) < 1 or self.drop < 0:
            raise ValueError('AFMF window, batch size, epochs and patience must be positive; drop must be nonnegative')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scores = None

    def _loader(self, data, shuffle, drop_last):
        if not len(data):
            raise ValueError('AFMF training and validation segments must not be empty')
        if len(data) < self.window:
            data = np.concatenate((np.repeat(data[:1], self.window - len(data), axis=0), data), axis=0)
        windows = _Windows(data, self.window)
        # Keep upstream's full-batch training behavior when at least one exists.
        return DataLoader(windows, batch_size=self.batch_size, shuffle=shuffle,
                          drop_last=drop_last and len(windows) >= self.batch_size)

    def train_valid_phase(self, tsTrain):
        self.model = None
        self.scores = None
        train = _series(tsTrain.train)
        valid_raw = getattr(tsTrain, 'valid', None)
        valid = None if valid_raw is None else _series(valid_raw)
        if valid is None or len(valid) == 0 or (valid.shape == train.shape and np.array_equal(valid, train)):
            split = int(len(train) * 0.8)
            train, valid = train[:split], train[split:]
        if not len(train) or not len(valid):
            raise ValueError('AFMF training and validation segments must not be empty')
        if valid.shape[1] != train.shape[1]:
            raise ValueError('AFMF validation channel count differs from training')
        self.channels = train.shape[1]
        # Dataset preset channel counts cannot establish the layout of prepared arrays.
        # Explicit metadata may identify the leading continuous channels.
        info = getattr(tsTrain, 'info', None) or {}
        self.out_channels = int(info.get('out_variate', self.channels))
        if not 1 <= self.out_channels <= self.channels:
            raise ValueError('AFMF out_variate metadata must identify leading channels')
        self.scaler = None
        if not self.params.get('LIN', False):
            report_progress('fit_scaler_start', device=self.device)
            self.scaler = StandardScaler().fit(train)
            report_progress('fit_scaler_complete', device=self.device)
            train = self.scaler.transform(train)
            valid = self.scaler.transform(valid)
        train_loader = self._loader(train, True, True)
        valid_loader = self._loader(valid, True, True)
        if self.params.get('reproducible', False):
            np.random.seed(4321)
            torch.manual_seed(4321)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(4321)
            torch.backends.cudnn.deterministic = True
        p = self.params
        blocks = int(p.get('block_nums', 3))
        pyramid = int(p.get('pyramid', 1))
        if self.window % (2 ** blocks) or not 1 <= pyramid <= blocks:
            raise ValueError('AFMF input_len must be divisible by 2**block_nums and pyramid must be between 1 and block_nums')
        self.model = _rtnet()(self.channels, self.out_channels, self.window,
                              int(p.get('kernel', 3)), blocks, int(p.get('d_model', 32)),
                              pyramid, bool(p.get('LIN', False)), float(p.get('dropout', 0.05))).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(p.get('learning_rate', 0.0001)))
        criterion = torch.nn.MSELoss()
        best, best_state, stale = float('inf'), None, 0
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch in progress_iter(train_loader, 'fit', unit='batch', total=len(train_loader),
                                       device=self.device, epoch=epoch, epochs=self.epochs):
                optimizer.zero_grad()
                pred, target = self.model(batch.to(self.device))
                loss = criterion(pred, target)
                loss.backward()
                optimizer.step()
            self.model.eval()
            losses = []
            with torch.no_grad():
                for batch in progress_iter(valid_loader, 'validate', unit='batch', total=len(valid_loader),
                                           device=self.device, epoch=epoch, epochs=self.epochs):
                    pred, target = self.model(batch.to(self.device))
                    losses.append(criterion(pred, target).item())
            val_loss = float(np.mean(losses))
            if val_loss <= best:
                best, stale = val_loss, 0
                best_state = deepcopy(self.model.state_dict())
            else:
                stale += 1
                if stale >= self.patience:
                    break
            schedule = p.get('lradj', 'type1')
            if schedule == 'type1':
                for group in optimizer.param_groups:
                    group['lr'] *= 0.5
            elif schedule == 'type2':
                rates = {2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 10: 1e-7, 15: 1e-8, 20: 5e-8}
                if epoch in rates:
                    for group in optimizer.param_groups:
                        group['lr'] = rates[epoch]
            else:
                raise ValueError('AFMF supports type1 or type2 learning-rate adjustment')
        if best_state is None:
            raise ValueError('AFMF validation produced no finite loss')
        self.model.load_state_dict(best_state)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('AFMF must be trained before scoring')
        self.scores = None
        test = _series(tsData.test)
        if test.shape[1] != self.channels:
            raise ValueError('AFMF test channel count differs from training')
        if len(test) == 0:
            self.scores = np.empty(0, dtype=np.float64)
            return
        if self.scaler is not None:
            test = self.scaler.transform(test)
        padded = np.concatenate((np.repeat(test[:1], self.window - 1, axis=0), test), axis=0)
        loader = self._loader(padded, False, False)
        errors = []
        masked = [[] for _ in range(self.drop)]
        self.model.eval()
        with torch.no_grad():
            for batch in progress_iter(loader, 'score', unit='batch', total=len(loader), device=self.device):
                batch = batch.to(self.device)
                pred, target = self.model(batch.clone())
                errors.append(((pred - target) ** 2).cpu().numpy().reshape(-1, self.out_channels))
                for index in range(self.drop):
                    pred_drop, _ = self.model(batch.clone(), index + 1)
                    masked[index].append(((pred_drop - target) ** 2).cpu().numpy().reshape(-1, self.out_channels))
        mse = np.nan_to_num(np.concatenate(errors), nan=0.0, posinf=0.0, neginf=0.0)
        if self.drop:
            report_progress('pam_adjustment_start', device=self.device)
            initial = mse.mean(axis=1)
            threshold = np.percentile(initial, 100 - float(self.params.get('anomaly_ratio', 1.5)))
            masks = {i: np.nan_to_num(np.concatenate(parts), nan=0.0, posinf=0.0, neginf=0.0)
                     for i, parts in enumerate(masked)}
            with np.errstate(divide='ignore', invalid='ignore'):
                mse, _ = anomaly_adjustment((initial > threshold).astype(int), masks, mse,
                                            self.out_channels, float(self.params.get('thresh', 3)), self.drop)
            report_progress('pam_adjustment_complete', device=self.device)
        self.scores = np.nan_to_num(mse.mean(axis=1), nan=0.0, posinf=0.0, neginf=0.0)

    def anomaly_score(self):
        if self.scores is None:
            raise RuntimeError('AFMF must be scored before retrieving anomaly scores')
        return self.scores
