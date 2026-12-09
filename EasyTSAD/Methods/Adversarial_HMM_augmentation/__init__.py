"""Register the adapter and accommodate the upstream scalar gradient mean."""
import importlib
import numpy as np

_module = importlib.import_module('.Adversarial_HMM_augmentation', __name__)
_original_gradient = _module._gradient

def _gradient_with_broadcast_mean(mean, covariance, data):
    # Upstream passes the state's first mean component; make its intended
    # broadcasting explicit so the gradient can index every feature.
    return _original_gradient(np.broadcast_to(mean, (data.shape[1],)), covariance, data)

_module._gradient = _gradient_with_broadcast_mean
Adversarial_HMM_augmentation = _module.Adversarial_HMM_augmentation
__all__ = ['Adversarial_HMM_augmentation']
