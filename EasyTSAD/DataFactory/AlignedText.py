"""Optional timestamp and text sidecars for prepared time series datasets."""
from pathlib import Path

import numpy as np


def load_aligned_text(directory, info, train_length, test_length):
    if "text" not in info.get("modalities", []):
        return {}
    directory = Path(directory)
    result = {}
    for split, length in (("train", train_length), ("test", test_length)):
        text = np.load(directory / f"{split}_text.npy", allow_pickle=False)
        time = np.load(directory / f"{split}_time.npy", allow_pickle=False)
        if (text.shape != (length,) or text.dtype.kind != "U" or time.shape != (length,)
                or time.dtype.kind not in "iu" or np.any(time[1:] <= time[:-1])):
            raise ValueError(f"{directory} has misaligned {split} text or timestamps")
        result[f"{split}_text"] = text
        result[f"{split}_time"] = time
    return result
