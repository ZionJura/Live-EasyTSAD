"""EasyTSAD interface to the official ATF-UAD reconstruction network."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.src.AnomalyTransformer import TimeReconstructor, FrequenceReconstructor


class _Network(nn.Module):
    """ATF_UAD from upstream src/models.py, with explicit configuration."""
    def __init__(self, features, p):
        super().__init__()
        self.n_window = int(p['window_size'])
        self.n_feats = features
        self.sigma = float(p['sigma'])
        self.beta = float(p['beta'])
        d_model, step = int(p['d_model']), int(p['step_size'])
        self.reconstructor = TimeReconstructor(self.n_window, features, d_model, step_size=step,
                                               dropout=float(p['time_dropout']))
        self.frequency_rec = FrequenceReconstructor(self.n_window, features, d_model, step_size=step,
                                                     dropout=float(p['frequency_dropout']))
        self.alpha = nn.Parameter(torch.ones(1, 1, features))
        self.re_linear = nn.Linear(self.n_window, 1)

    def forward(self, current):
        frequency = self.frequency_rec(current.permute(1, 0, 2))
        time, _ = self.reconstructor(current.permute(1, 0, 2))
        output = (1 - self.beta) * time + self.beta * self.alpha * frequency
        output = self.re_linear(output.permute(0, 2, 1)).permute(0, 2, 1)
        return output.permute(1, 0, 2), [frequency.permute(1, 0, 2), time.permute(1, 0, 2)]


def _array(values, features=None):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError('ATF_UAD requires a nonempty time-by-feature array')
    if features is not None and x.shape[1] != features:
        raise ValueError('ATF_UAD feature counts must match across splits')
    if not np.isfinite(x).all():
        raise ValueError('ATF_UAD requires finite input values')
    return x


class _Windows(Dataset):
    def __init__(self, values, width):
        self.values = torch.as_tensor(values, dtype=torch.float64)
        self.width = width

    def __len__(self):
        return len(self.values)

    def __getitem__(self, i):
        start = max(0, i - self.width)
        window = self.values[start:i]
        missing = self.width - len(window)
        if missing:
            window = torch.cat((self.values[0:1].expand(missing, -1), window), dim=0)
        return window


class ATF_UAD(BaseMethod):
    def __init__(self, params):
        self.params = dict(window_size=10, stride=1, d_model=64, batch_size=128,
                           learning_rate=0.05, beta=0.5, sigma=0.01, step_size=2,
                           time_dropout=0.1, frequency_dropout=0.5, weight_decay=1e-5,
                           scheduler_step_size=5, scheduler_gamma=0.9, epochs=10,
                           patience=3, normalize=False)
        self.params.update(params)
        p = self.params
        if (int(p['window_size']) < 2 or int(p['window_size']) % 2 or
                int(p['step_size']) < 1 or int(p['window_size']) % int(p['step_size']) or
                int(p['d_model']) < 2 or int(p['d_model']) % 2 or
                int(p['stride']) != 1 or int(p['batch_size']) < 1 or
                int(p['epochs']) < 1 or int(p['patience']) < 1):
            raise ValueError('ATF_UAD requires an even window and model width, divisible window/step, stride 1, and positive batch size, epochs and patience')
        self.model = None
        self.score = None

    def _loader(self, values, inference=False):
        # Upstream uses the complete split as one inference batch. Its attention
        # softmax includes the batch dimension, so batching changes the result.
        batch_size = len(values) if inference else int(self.params['batch_size'])
        return DataLoader(_Windows(values, int(self.params['window_size'])),
                          batch_size=batch_size, shuffle=False)

    def _transform(self, values):
        if self.params['normalize']:
            return (values - self.minimum) / self.scale
        return values

    def train_valid_phase(self, tsTrain):
        p = self.params
        train = _array(tsTrain.train)
        self.features = train.shape[1]
        valid = _array(tsTrain.valid, self.features)
        if p['normalize']:
            report_progress('fit training normalization', device='cpu')
            self.minimum = train.min(axis=0)
            self.scale = train.max(axis=0) - self.minimum + 0.0001
            report_progress('training normalization fitted', device='cpu')
        train, valid = self._transform(train), self._transform(valid)
        train_loader, valid_loader = self._loader(train), self._loader(valid, inference=True)
        self.model = _Network(self.features, p).double()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=float(p['learning_rate']),
                                      weight_decay=float(p['weight_decay']))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, int(p['scheduler_step_size']),
                                                   gamma=float(p['scheduler_gamma']))
        epochs = int(p['epochs'])
        best, stale = None, 0
        for epoch in range(1, epochs + 1):
            self.model.train()
            losses = []
            for batch in progress_iter(train_loader, 'training', unit='batch', total=len(train_loader),
                                       device='cpu', epoch=epoch, epochs=epochs):
                window = batch.permute(1, 0, 2)
                target = window[-1:]
                reconstruction, branches = self.model(window)
                disagreement = (branches[0] - branches[1]).square()
                loss1 = (reconstruction - target).square() - self.model.sigma * disagreement
                loss2 = disagreement.mean()
                loss1 = loss1.mean()
                losses.append(loss1.item())
                optimizer.zero_grad()
                loss2.backward(retain_graph=True)
                loss1.backward()
                optimizer.step()
            scheduler.step()
            self.model.eval()
            validation_losses = []
            with torch.no_grad():
                for batch in progress_iter(valid_loader, 'validation', unit='batch', total=len(valid_loader),
                                           device='cpu', epoch=epoch, epochs=epochs):
                    window = batch.permute(1, 0, 2)
                    reconstruction, _ = self.model(window)
                    validation_losses.append((reconstruction - window[-1:]).square().mean().item())
            self.validation_loss = float(np.mean(validation_losses))
            loss = float(np.mean(losses))
            if not np.isfinite(loss) or not np.isfinite(self.validation_loss):
                raise ValueError('ATF_UAD training or validation produced a nonfinite loss')
            if best is None or loss <= best:
                best, stale = loss, 0
            else:
                stale += 1
                if stale >= int(p['patience']):
                    break

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('Train ATF_UAD before scoring')
        values = self._transform(_array(tsData.test, self.features))
        loader = self._loader(values, inference=True)
        scores = []
        self.model.eval()
        with torch.no_grad():
            for batch in progress_iter(loader, 'test reconstruction', unit='batch', total=len(loader), device='cpu'):
                window = batch.permute(1, 0, 2)
                reconstruction, _ = self.model(window)
                scores.append((reconstruction - window[-1:]).square().mean(dim=2).squeeze(0).numpy())
        self.score = np.concatenate(scores)
        if not np.isfinite(self.score).all():
            raise ValueError('ATF_UAD produced nonfinite anomaly scores')

    def anomaly_score(self):
        return self.score
