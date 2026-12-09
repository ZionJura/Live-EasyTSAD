"""EasyTSAD adapter for the official transductive MMPAD submission."""

import numpy as np

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.mmpad_submission.wrapper_mmp_ad import (
    MMPAD_RUN_DEFAULTS,
    resolve_mmpad_params,
    run_MMPAD,
)
from .upstream.mmpad_submission.util import resolve_n_dim


def _series(value, name):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MMPAD {name} must contain numeric values") from exc
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
        raise ValueError(f"MMPAD {name} must have shape (time,) or (time, channels) and be nonempty")
    if not np.isfinite(array).all():
        raise ValueError(f"MMPAD {name} must contain only finite values")
    return array


class MMPAD(BaseMethod):
    def __init__(self, params):
        super().__init__()
        unknown = set(params) - set(MMPAD_RUN_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown MMPAD parameters: {sorted(unknown)}")
        self.params = resolve_mmpad_params(params)
        if self.params['use_train_reference']:
            raise ValueError("MMPAD submission requires use_train_reference=False")
        if int(self.params['n_neighbor']) < 1:
            raise ValueError("MMPAD n_neighbor must be positive")
        if int(self.params['n_job']) != -1 and int(self.params['n_job']) < 1:
            raise ValueError("MMPAD n_job must be positive or -1")
        if int(self.params['post_processing']) not in (0, 1, 2):
            raise ValueError("MMPAD post_processing must be 0, 1, or 2")
        self._channels = None
        self._score = None

    def train_valid_phase(self, tsTrain):
        self._score = None
        channels = None
        for name in progress_iter(('train', 'valid'), 'validate input', unit='split', total=2):
            data = _series(getattr(tsTrain, name), name)
            if channels is None:
                channels = data.shape[1]
                resolve_n_dim(self.params['n_dim'], channels)
            elif data.shape[1] != channels:
                raise ValueError('MMPAD train and valid channel counts differ')
        self._channels = channels

    def test_phase(self, tsData):
        self._score = None
        data = _series(tsData.test, 'test')
        if self._channels is not None and data.shape[1] != self._channels:
            raise ValueError('MMPAD train and test channel counts differ')
        resolve_n_dim(self.params['n_dim'], data.shape[1])
        # The upstream fit computes the complete self-join and score and has no
        # progress callback. Mark its boundaries without inventing intermediate counts.
        report_progress('MMPAD self-join scoring started', device=self.params['backend'])
        try:
            score = run_MMPAD(data, **self.params)
        except Exception as exc:
            raise RuntimeError('MMPAD self-join scoring failed; the series may be too short or degenerate for the selected window and neighbors') from exc
        report_progress('MMPAD self-join scoring completed', device=self.params['backend'])
        score = np.asarray(score, dtype=float)
        if score.ndim != 1 or score.shape[0] != data.shape[0] or not np.isfinite(score).all():
            raise ValueError('MMPAD returned invalid or misaligned scores')
        self._score = score

    def anomaly_score(self):
        if self._score is None:
            raise RuntimeError('Call test_phase before anomaly_score')
        return self._score
