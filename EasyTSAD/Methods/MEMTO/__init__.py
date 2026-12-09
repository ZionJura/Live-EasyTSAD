import kmeans_pytorch as _kmeans_module
from .kmeans_progress import instrument_kmeans as _instrument_kmeans

# The adapter binds kmeans at import time; restore the dependency immediately.
_original_kmeans = _kmeans_module.kmeans
try:
    _kmeans_module.kmeans = _instrument_kmeans(_original_kmeans)
    from .MEMTO import MEMTO
finally:
    _kmeans_module.kmeans = _original_kmeans

__all__ = ["MEMTO"]
