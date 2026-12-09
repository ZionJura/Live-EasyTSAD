"""EasyTSAD interface to the official AnomalyBERT implementation."""
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import torch
from torch import nn
from timm.scheduler.cosine_lr import CosineLRScheduler

from .. import BaseMethod
from ...Runtime.Progress import progress_iter

_UPSTREAM = Path(__file__).resolve().parent / 'upstream'


def _upstream_model():
    # The upstream files use top-level ``models`` and ``utils`` imports. Load
    # them under this package instead, so other methods cannot shadow them.
    from .upstream.utils.functions import clone_layer
    from timm.models.layers import trunc_normal_
    namespace = {'__file__': str(_UPSTREAM / 'models' / 'transformer.py'),
                 'clone_layer': clone_layer}
    source = (_UPSTREAM / 'models' / 'transformer.py').read_text()
    source = source.replace('from utils.functions import clone_layer', '')
    exec(compile(source, namespace['__file__'], 'exec'), namespace)
    model_ns = {'__file__': str(_UPSTREAM / 'models' / 'anomaly_transformer.py'),
                'get_transformer_encoder': namespace['get_transformer_encoder']}
    source = (_UPSTREAM / 'models' / 'anomaly_transformer.py').read_text()
    source = source.replace('from models.transformer import get_transformer_encoder', '')
    exec(compile(source, model_ns['__file__'], 'exec'), model_ns)
    return model_ns['get_anomaly_transformer']


def _fit_official(model, train_data, options, device):
    """Run the upstream training body, omitting its test-label diagnostics.

    Extracting the body keeps the original corruption and update operations in
    the checked-in upstream source. Progress counts completed optimizer steps.
    """
    path = _UPSTREAM / 'train.py'
    source = path.read_text()
    start = source.index('    def replacing_weights(interval_len):')
    end = source.index("    torch.save(model.state_dict(), os.path.join(log_dir, 'state_dict.pt'))", start)
    body = source[start:end]
    summary_start = body.index('        # Print training summary.')
    summary_end = body.index('        # Update gradients.', summary_start)
    body = body[:summary_start] + body[summary_end:]
    old = 'for i in range(options.initial_iter, max_iters):'
    new = ("for i in progress_iter(range(options.initial_iter, max_iters), "
           "'fit', unit='iteration', total=max_iters-options.initial_iter, device=device):")
    if old not in body:
        raise RuntimeError('Unexpected upstream training loop')
    body = body.replace(old, new, 1)
    header = '''def fit(model, train_data, options, device):
    data_seq_len = options.n_features * options.patch_size
    d_data = train_data.shape[1]
    replacing_data = train_data
    numerical_column = np.arange(d_data)
    num_numerical = d_data
    categorical_column = np.array([], dtype=int)
    num_categorical = 0
    n_batch = options.batch_size
    max_iters = options.max_steps + 1
    valid_index_list = np.arange(len(train_data) - data_seq_len)
    lr = options.lr
    train_loss = nn.BCELoss().to(device)
    sigmoid = nn.Sigmoid().to(device)
'''
    namespace = {'np': np, 'torch': torch, 'nn': nn,
                 'CosineLRScheduler': CosineLRScheduler, 'progress_iter': progress_iter}
    exec(compile(header + body, str(path), 'exec'), namespace)
    namespace['fit'](model, train_data, options, device)


class AnomalyBERT(BaseMethod):
    def __init__(self, params):
        defaults = dict(lr=1e-4, max_steps=150000, initial_iter=0, batch_size=16,
                        n_features=512, patch_size=4, d_embed=512, n_layer=6,
                        n_head=8, hidden_dim_rate=4., dropout=0.1,
                        relative_position_embedding=True, replacing_rate_max=0.15,
                        soft_replacing=0.5, uniform_replacing=0.15, peak_noising=0.15,
                        length_adjusting=0., white_noising=0., flip_replacing_interval='all',
                        replacing_weight=0.7, window_sliding=16, loss='bce',
                        grad_clip_norm=1.0)
        defaults.update(params)
        self.options = SimpleNamespace(**defaults)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.__anomaly_score = None

    @staticmethod
    def _array(values):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or not len(values) or not values.shape[1] or not np.isfinite(values).all():
            raise ValueError('Expected a nonempty finite time-by-channel array')
        return values

    def _transform(self, values):
        values = self._array(values)
        if values.shape[1] != len(self.minimum):
            raise ValueError('Channel count differs from training data')
        return ((values - self.minimum) / self.scale).astype(np.float32)

    def train_valid_phase(self, tsTrain):
        p = self.options
        train = self._array(tsTrain.train)
        self.minimum = train.min(axis=0)
        self.scale = train.max(axis=0) - self.minimum
        self.scale[self.scale == 0] = 1
        train = self._transform(train)
        if tsTrain.valid is not None and len(tsTrain.valid):
            self._transform(tsTrain.valid)
        window = p.n_features * p.patch_size
        if len(train) <= window:
            raise ValueError('AnomalyBERT requires training length greater than its window size')
        if p.loss != 'bce':
            raise ValueError('Only the official BCE anomaly scoring mode is supported')
        if p.initial_iter < 0 or p.max_steps < p.initial_iter:
            raise ValueError('Invalid training iteration range')
        if p.batch_size <= 0 or p.window_sliding <= 0 or window % p.window_sliding:
            raise ValueError('Batch size and window stride must be positive and stride must divide the window')
        self.model = _upstream_model()(input_d_data=train.shape[1], output_d_data=1,
                    patch_size=p.patch_size, d_embed=p.d_embed,
                    hidden_dim_rate=p.hidden_dim_rate, max_seq_len=p.n_features,
                    positional_encoding=None, relative_position_embedding=p.relative_position_embedding,
                    transformer_n_layer=p.n_layer, transformer_n_head=p.n_head,
                    dropout=p.dropout).to(self.device)
        self.model.train()
        _fit_official(self.model, train, p, self.device)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('Train AnomalyBERT before scoring')
        data = self._transform(tsData.test)
        length = len(data)
        p = self.options
        window = p.n_features * p.patch_size
        if length < window:
            data = np.pad(data, ((0, window - length), (0, 0)), mode='edge')
        # Same starts as upstream estimate: all stride-aligned complete windows
        # and one final window ending at the division boundary.
        last = len(data) - window
        starts = list(range(0, last, p.window_sliding)) + [last]
        sums = np.zeros(len(data), dtype=np.float64)
        counts = np.zeros(len(data), dtype=np.int64)
        batches = range(0, len(starts), p.batch_size)
        self.model.eval()
        with torch.no_grad():
            for first in progress_iter(batches, 'score', unit='batch', total=len(batches), device=self.device):
                positions = starts[first:first + p.batch_size]
                x = torch.from_numpy(np.stack([data[i:i + window] for i in positions])).to(self.device)
                scores = torch.sigmoid(self.model(x)).squeeze(-1).cpu().numpy()
                for pos, score in zip(positions, scores):
                    sums[pos:pos + window] += score
                    counts[pos:pos + window] += 1
        self.__anomaly_score = (sums[:length] / counts[:length]).astype(np.float32)

    def anomaly_score(self):
        return self.__anomaly_score
