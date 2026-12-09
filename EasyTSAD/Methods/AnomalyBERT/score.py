"""Official estimator batch/window layout with EasyTSAD progress reporting."""
import numpy as np
import torch
from ...Runtime.Progress import progress_iter


def test_phase(self, tsData):
    if self.model is None:
        raise RuntimeError('Train AnomalyBERT before scoring')
    data = self._transform(tsData.test)
    length = len(data)
    p = self.options
    window = p.n_features * p.patch_size
    if length < window:
        data = np.pad(data, ((0, window - length), (0, 0)), mode='edge')
    last_window = len(data) - window + 1
    batch_sliding = p.batch_size * window
    stride_batch = p.batch_size * p.window_sliding
    batches = []
    first_after_bulk = 0
    for first in range(0, last_window - batch_sliding + 1, batch_sliding):
        for offset in range(first, first + window, p.window_sliding):
            batches.append(list(range(offset, offset + batch_sliding, window)))
        first_after_bulk = first + batch_sliding
    ends = list(range(first_after_bulk + stride_batch, last_window, stride_batch)) + [last_window]
    for first, last in zip(range(first_after_bulk, last_window, stride_batch), ends):
        batches.append(list(range(first, last - 1, p.window_sliding)) + [last - 1])
    sums = np.zeros(len(data), dtype=np.float64)
    counts = np.zeros(len(data), dtype=np.int64)
    self.model.eval()
    with torch.no_grad():
        for positions in progress_iter(batches, 'score', unit='batch', total=len(batches), device=self.device):
            x = torch.from_numpy(np.stack([data[i:i + window] for i in positions])).to(self.device)
            scores = torch.sigmoid(self.model(x)).squeeze(-1).cpu().numpy()
            for pos, score in zip(positions, scores):
                sums[pos:pos + window] += score
                counts[pos:pos + window] += 1
    self._AnomalyBERT__anomaly_score = (sums[:length] / counts[:length]).astype(np.float32)
