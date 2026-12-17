"""Thin comparison bridge for the retained TAB PyodLODA module.

Bind ``module`` to upstream/ts_benchmark/baselines/tods/third_party/tods/
detection_algorithm/PyodLODA.py. Its LODAPrimitive constructor creates the official
PyOD detector in ``_clf``; use that detector directly to avoid unrelated D3M
container metadata. No LODA algorithm is implemented here.
"""

import numpy as np


def _rows(values):
    values = np.asarray(values)
    if values.ndim == 1:
        return values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError("LODA expects a one- or two-dimensional time series")
    return values


def score(module, probe):
    """Fit official LODA on probe['train'] and score probe['values'] in row order.

    Optional probe['params'] supplies the adapter's constructor parameters and
    seed. Defaults are the retained TAB primitive defaults and benchmark seed.
    The official fit and decision_function calls have no progress callbacks.
    """
    train = _rows(probe["train"])
    values = _rows(probe["values"])
    params = probe.get("params", {})
    overrides = {
        key: params[key]
        for key in ("n_bins", "n_random_cuts", "contamination")
        if key in params
    }
    hyperparams = module.Hyperparams.defaults().replace(overrides)
    state = np.random.get_state()
    try:
        np.random.seed(params.get("seed", 2021))
        primitive = module.LODAPrimitive(hyperparams=hyperparams)
        detector = primitive._clf
        # Begin/end callback-free official PyOD fit, using the retained constructor.
        detector.fit(train)
        # Begin/end callback-free official PyOD scoring; no sign or time shift.
        scores = np.asarray(detector.decision_function(values)).reshape(-1)
        if scores.size != values.shape[0]:
            raise ValueError("Official LODA must return one anomaly score per row")
        return scores
    finally:
        np.random.set_state(state)
