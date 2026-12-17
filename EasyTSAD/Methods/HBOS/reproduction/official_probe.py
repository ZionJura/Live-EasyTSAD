"""Thin comparison bridge for retained TODS detection_algorithm/PyodHBOS.py.

The controller supplies that official module as ``module``. Numerical fitting
and scoring stay in its HBOSPrimitive and underlying PyOD implementation.
"""

import numpy as np


def _rows(values):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("HBOS expects a time-by-feature array")
    return values


def score(module, probe):
    """Fit official defaults on probe['train']; score probe['values'] by row."""
    train = _rows(probe["train"])
    values = _rows(probe["values"])
    if train.shape[1] != values.shape[1]:
        raise ValueError("HBOS train and test feature counts must match")

    # Match BaseSKI's primitive construction and numeric DataFrame conversion.
    primitive = module.HBOSPrimitive(
        hyperparams=module.HBOSPrimitive.metadata.get_hyperparams().defaults()
    )
    columns = [str(index) for index in range(train.shape[1])]
    primitive.set_training_data(
        inputs=module.Inputs(train, columns=columns, generate_metadata=True)
    )
    primitive.fit()
    result = primitive.produce_score(
        inputs=module.Inputs(values, columns=columns, generate_metadata=True)
    )
    scores = np.asarray(result.value.values).reshape(-1)
    if scores.shape != (len(values),):
        raise ValueError("Official HBOS must return one score per input row")
    return scores
