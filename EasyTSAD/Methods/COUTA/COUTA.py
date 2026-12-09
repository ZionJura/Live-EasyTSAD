"""EasyTSAD adapter for the official COUTA implementation."""
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _upstream_module():
    # Resolve upstream's top-level ``src`` imports without occupying the common
    # global module name, which may belong to another method in the process.
    path = Path(__file__).parent / 'upstream/src/algorithms/couta_algo.py'
    source = path.read_text(encoding='utf-8')
    source = source.replace('from src.algorithms.algorithm_utils import EarlyStopping, get_sub_seqs',
                            'from .algorithm_utils import EarlyStopping, get_sub_seqs')
    source = source.replace('from src.algorithms.net import NetModule',
                            'from .net import NetModule')
    package_name = __package__ + '._upstream_algorithms'
    # Load only the detector modules. The upstream src initializer imports
    # benchmark utilities through the top-level package name.
    upstream_package = types.ModuleType(package_name)
    upstream_package.__path__ = [str(path.parent)]
    sys.modules.setdefault(package_name, upstream_package)
    module = types.ModuleType(package_name + '._couta_adapter')
    module.__package__ = package_name
    module.__file__ = str(path)
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def _frame(values):
    data = np.asarray(values, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[1] == 0 or data.shape[0] == 0:
        raise ValueError('COUTA requires a nonempty time-by-channel numeric array')
    return pd.DataFrame(data.copy())


class COUTA(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        requested = self.params.get('device', 'cuda')
        if requested == 'auto' or (str(requested).startswith('cuda') and not torch.cuda.is_available()):
            self.params['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = self.params.get('device', 'cpu')
        self.model = None
        self.score = None

    def _scale(self, frame, training=False):
        if training:
            self.minimum, self.maximum = frame.min(), frame.max()
        if frame.shape[1] != len(self.minimum):
            raise ValueError('COUTA train and test channel counts must match')
        for col in frame.columns:
            lo, hi = self.minimum[col], self.maximum[col]
            if hi != lo:
                frame[col] = (frame[col] - lo) / (hi - lo)
                if not training:
                    frame[col] = frame[col].clip(-4, 5)
            elif lo != 0:
                frame[col] = frame[col] / lo
        return frame.interpolate().bfill()

    def _install_progress(self, module):
        state = {'stage': None, 'epoch': 0}
        owner = self

        class ProgressLoader(DataLoader):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if state['stage'] == 'fit':
                    if kwargs.get('shuffle', False):
                        if state['epoch'] == 0:
                            self.step = 'initialize center'
                            state['epoch'] = -1
                        else:
                            state['epoch'] = max(0, state['epoch']) + 1
                            self.step = 'train'
                    else:
                        self.step = 'validation'
                else:
                    self.step = 'score'

            def __iter__(self):
                epoch = state['epoch'] if self.step in ('train', 'validation') else None
                return iter(progress_iter(super().__iter__(), self.step, unit='batch',
                                          total=len(self), device=owner.device,
                                          epoch=epoch, epochs=owner.params.get('num_epochs', 40) if epoch is not None else None))

        module.DataLoader = ProgressLoader
        return state

    def train_valid_phase(self, tsTrain):
        frame = _frame(tsTrain.train)
        seq_len = int(self.params.get('sequence_length', 100))
        stride = int(self.params.get('stride', 1))
        batch = int(self.params.get('batch_size', 64))
        fraction = float(self.params.get('train_val_pc', 0.25))
        if seq_len <= 0 or stride <= 0 or batch <= 0 or not 0 <= fraction < 1:
            raise ValueError('COUTA requires positive sequence length, stride and batch size, and 0 <= train_val_pc < 1')
        windows = max(0, (len(frame) - seq_len) // stride + 1)
        held_out = int(fraction * windows)
        train_windows = windows - held_out if fraction == 0 or held_out else 0
        if train_windows < batch:
            raise ValueError('COUTA requires at least one full training batch after its internal window split')
        frame = self._scale(frame, training=True)
        module = _upstream_module()
        self._progress_state = self._install_progress(module)
        options = dict(self.params)
        options['device'] = self.device
        options.setdefault('model_dir', str(Path(__file__).parent / 'runtime_model'))
        self.model = module.COUTA(**options)
        self._progress_state['stage'] = 'fit'
        report_progress('fit COUTA', device=self.device)
        self.model.fit(frame)
        report_progress('fit COUTA complete', device=self.device)

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('COUTA must be fitted before scoring')
        frame = _frame(tsData.test)
        if len(frame) < self.model.seq_len:
            raise ValueError('COUTA test series must be at least sequence_length timestamps long')
        frame = self._scale(frame)
        self._progress_state['stage'] = 'score'
        report_progress('predict COUTA', device=self.device)
        self.score = np.asarray(self.model.predict(frame)['score_t'])
        report_progress('predict COUTA complete', device=self.device)

    def anomaly_score(self):
        return self.score
