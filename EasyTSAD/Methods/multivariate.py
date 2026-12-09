"""Window a time-by-channel array without materializing every window."""

import numpy as np
import torch
from torch.utils.data import Dataset


class MultivariateWindows(Dataset):
    def __init__(self, values, width, *, stride=1, cover_tail=False, history=False):
        values = np.asarray(values)
        if values.ndim != 2 or not values.shape[1] or not len(values):
            raise ValueError("Expected nonempty multivariate input [time, channels]")
        if width < 1 or stride < 1 or (cover_tail and stride != width):
            raise ValueError("Invalid multivariate window or stride")
        self.values = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
        self.width = width
        self.history = history
        if history:
            if stride != 1 or cover_tail:
                raise ValueError("Causal windows require unit stride")
            self.starts = range(len(values))
        elif len(values) < width:
            if not cover_tail:
                raise ValueError(f"Multivariate split has {len(values)} samples, needs {width}")
            self.starts = (0,)
        else:
            self.starts = range(0, len(values) - width + 1, stride)
            if cover_tail and self.starts[-1] != len(values) - width:
                self.starts = (*self.starts, len(values) - width)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        if self.history:
            end = start + 1
            first = max(0, end - self.width)
            window = self.values[first:end]
            if end < self.width:
                window = torch.cat((self.values[:1].expand(self.width - end, -1), window))
            return window
        window = self.values[start:start + self.width]
        if len(window) < self.width:
            window = torch.cat((window, window[-1:].expand(self.width - len(window), -1)))
        return window

    def align_blocks(self, scores):
        """Use each full block once and append only uncovered tail timestamps."""
        scores = np.asarray(scores)
        if scores.shape != (len(self), self.width):
            raise ValueError(f"Expected one score per window position, got {scores.shape}")
        pieces = []
        end = 0
        for start, block in zip(self.starts, scores):
            stop = min(start + self.width, len(self.values))
            pieces.append(block[end - start:stop - start])
            end = stop
        return np.concatenate(pieces)
