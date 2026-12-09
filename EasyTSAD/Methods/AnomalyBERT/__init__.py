from .AnomalyBERT import AnomalyBERT
from .score import test_phase as _official_test_phase

# Use the upstream estimator's exact batching and final-window layout.
AnomalyBERT.test_phase = _official_test_phase

__all__ = ['AnomalyBERT']
