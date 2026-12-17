"""Thin score bridge for the controller-bound retained HYDRA source.

Use the supplied module itself: do not import the reproduction or substitute
another upstream implementation. The controller currently selects the bundled
TSB-AD HYDRA class; its differences from the standalone loader must remain
visible to the paired audit.
"""

import inspect
import random

import numpy as np


def score(module, probe):
    """Return official point scores for the supplied deterministic series.

    HYDRA is training-free. As in upstream/HYDRA/main.py, only ``values`` is
    scored; a supplied ``train`` split is intentionally unused. Fixed settings
    follow main.py's effective window size and HYDRA_loader.py's defaults.
    """
    values = np.asarray(probe["values"], dtype=np.float64)
    if values.ndim not in (1, 2):
        raise ValueError("HYDRA expects values shaped [T] or [T, C]")
    if len(values) < 64:
        raise ValueError("HYDRA requires at least one complete 64-point window")
    if not np.isfinite(values).all():
        raise ValueError("HYDRA probe values must be finite")

    seed = int(probe.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    factory = module.HYDRA
    kwargs = dict(
        win_size=64,
        stride=1,
        K=2,
        include_all_windows=True,
        debug=False,
        ann_backend="auto",
        hnsw_M=16,
        hnsw_ef_construction=100,
        hnsw_ef=40,
        ann_threads=1,
    )
    # The standalone factory/class accepts these; the bundled TSB-AD class
    # does not. Keep their official values when supported by the bound API.
    parameters = inspect.signature(factory).parameters
    if "mode" in parameters:
        kwargs["mode"] = "approx"
    if "random_state" in parameters:
        kwargs["random_state"] = 42
    model = factory(**kwargs)
    model.compress_and_score_multi(values)
    point_scores, _ = model.ensemble_maxpool_windows()
    scores = np.asarray(point_scores, dtype=np.float64).ravel()
    # At stride 1 the official reverse windowing returns exactly T points.
    # Reject misalignment rather than inventing padding or truncating scores.
    if scores.size != len(values):
        raise ValueError("Official HYDRA score length does not match probe values")
    if not np.isfinite(scores).all():
        raise ValueError("Official HYDRA returned non-finite scores")
    return scores
