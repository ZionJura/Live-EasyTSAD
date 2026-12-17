"""Bridge the retained statsmodels ARIMA implementation to the probe input."""

import numpy as np


def score(module, probe):
    train = np.asarray(probe["train"], dtype=float).reshape(-1)
    values = np.asarray(probe["values"], dtype=float).reshape(-1)
    params = dict(probe.get("params", {}))
    for key in ("order", "seasonal_order"):
        if key in params:
            params[key] = tuple(params[key])
    current = module.ARIMA(endog=train, **params).fit()
    scores = np.empty(len(values), dtype=float)
    for index, value in enumerate(values):
        forecast = np.asarray(current.forecast(steps=1), dtype=float).reshape(-1)
        scores[index] = abs(float(value) - float(forecast[0]))
        current = current.append([value], refit=False)
    return scores
