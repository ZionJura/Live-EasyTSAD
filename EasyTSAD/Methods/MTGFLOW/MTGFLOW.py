"""EasyTSAD adapter for the official MTGFLOW window likelihood model."""
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _upstream_model():
    # Upstream uses a top-level `models` import and imports unused GUI modules.
    # Resolve its flow module in this package without changing global sys.path.
    from .upstream.models.NF import MAF
    path = Path(__file__).parent / 'upstream' / 'models' / 'MTGFLOW.py'
    source = path.read_text(encoding='utf-8')
    source = source.replace('from cgitb import reset', '')
    source = source.replace('from turtle import forward, shape', '')
    source = source.replace('from models.NF import MAF', '')
    namespace = {'__name__': __name__ + '._upstream_model', 'MAF': MAF}
    exec(compile(source, str(path), 'exec'), namespace)
    return namespace['MTGFLOW']


def _series(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError('MTGFLOW requires finite [time] or [time, channels] data')
    return values


class _Windows(Dataset):
    def __init__(self, values, window, stride, include_last):
        self.values = torch.from_numpy(np.asarray(values, dtype=np.float32))
        self.window = window
        self.starts = range(0, len(values) - window + int(include_last), stride)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        return self.values[start:start + self.window].T.unsqueeze(-1)


class MTGFLOW(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.window = int(params.get('window_size', 60))
        self.stride = int(params.get('stride_size', 10))
        self.batch_size = int(params.get('batch_size', 512))
        self.epochs = int(params.get('epochs', 40))
        if min(self.window, self.stride, self.batch_size, self.epochs) < 1:
            raise ValueError('MTGFLOW window, stride, batch size and epochs must be positive')
        if params.get('model', 'MAF') != 'MAF' or int(params.get('input_size', 1)) != 1:
            raise ValueError('MTGFLOW requires the upstream MAF with input_size=1')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scores = None

    def train_valid_phase(self, tsTrain):
        train = _series(tsTrain.train)
        if len(train) <= self.window:
            raise ValueError('MTGFLOW training requires more points than window_size')
        self.scores = None
        self.model = None
        seed = int(self.params.get('seed', 15))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        self.channels = train.shape[1]
        report_progress('fit_scaler', device=self.device)
        self.scaler = StandardScaler().fit(train)
        report_progress('prepare_training_windows', device=self.device)
        windows = _Windows(self.scaler.transform(train), self.window, self.stride, False)
        loader = DataLoader(windows, batch_size=self.batch_size, shuffle=True)
        model_class = _upstream_model()
        self.model = model_class(
            int(self.params.get('n_blocks', 1)), 1,
            int(self.params.get('hidden_size', 32)), int(self.params.get('n_hidden', 1)),
            self.window, self.channels, dropout=float(self.params.get('dropout', 0.0)),
            model='MAF', batch_norm=bool(self.params.get('batch_norm', False))
        ).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.params.get('lr', 0.002)),
                                     weight_decay=float(self.params.get('weight_decay', 0.0005)))
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch in progress_iter(loader, 'fit', unit='batch', total=len(loader),
                                       device=self.device, epoch=epoch, epochs=self.epochs):
                optimizer.zero_grad()
                loss = -self.model(batch.to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_value_(self.model.parameters(), float(self.params.get('grad_clip_value', 1.0)))
                optimizer.step()

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('MTGFLOW must be trained before scoring')
        self.scores = None
        test = _series(tsData.test)
        if test.shape[1] != self.channels:
            raise ValueError('MTGFLOW test channel count differs from training')
        if len(test) < self.window:
            raise ValueError('MTGFLOW test series must contain at least window_size points')
        report_progress('prepare_scoring_windows', device=self.device)
        windows = _Windows(self.scaler.transform(test), self.window, 1, True)
        loader = DataLoader(windows, batch_size=self.batch_size, shuffle=False)
        self.model.eval()
        parts = []
        with torch.no_grad():
            for batch in progress_iter(loader, 'score', unit='batch', total=len(loader), device=self.device):
                parts.append(-self.model.test(batch.to(self.device)).cpu().numpy())
        values = np.concatenate(parts)
        self.scores = np.concatenate((np.full(self.window - 1, values[0]), values))

    def anomaly_score(self):
        if self.scores is None:
            raise RuntimeError('MTGFLOW must be scored before retrieving anomaly scores')
        return self.scores
