"""Dynamic audit bridge for the retained CoInception normal anomaly path."""
import sys
from pathlib import Path

import numpy as np


def score(module, probe):
    # The controller binds module to upstream/modules/coinception.py.
    upstream = Path(module.__file__).resolve().parent.parent
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from tasks.anomaly_detection import eval_anomaly_detection

    train = np.asarray(probe.get("train", probe["values"]), dtype=np.float64).reshape(-1)
    values = np.asarray(probe["values"], dtype=np.float64).reshape(-1)
    if not len(train) or not len(values) or not np.isfinite(train).all() or not np.isfinite(values).all():
        raise ValueError("probe requires nonempty finite univariate train and values")
    mean, scale = train.mean(), train.std()
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    train, values = (train - mean) / scale, (values - mean) / scale
    model = module.CoInception(input_len=len(train), input_dims=1, output_dims=320,
                               hidden_dims=64, depth=3, device="cpu", lr=0.001,
                               batch_size=8, max_train_length=3000, temporal_unit=0)
    model.fit(train.reshape(1, -1, 1))

    # The evaluator only returns thresholded labels. Capture its own continuous
    # test_err_adj immediately after it is computed, before thresholding.
    class Captured(Exception):
        pass

    captured = []
    code = eval_anomaly_detection.__code__
    previous = sys.gettrace()
    def trace(frame, event, arg):
        if frame.f_code is code and event == "line" and "test_err_adj" in frame.f_locals:
            captured.append(np.array(frame.f_locals["test_err_adj"], dtype=float, copy=True))
            raise Captured()
        return trace

    labels_train = np.zeros(len(train), dtype=int)
    labels_test = np.zeros(len(values), dtype=int)
    try:
        sys.settrace(trace)
        eval_anomaly_detection(model, {"probe": train}, {"probe": labels_train},
                               {"probe": np.arange(len(train))}, {"probe": values},
                               {"probe": labels_test}, {"probe": np.arange(len(values))}, 0)
    except Captured:
        pass
    finally:
        sys.settrace(previous)
    if len(captured) != 1 or captured[0].shape != values.shape:
        raise RuntimeError("official evaluator did not yield aligned continuous scores")
    return np.where(np.isfinite(captured[0]), captured[0], 0.0)
