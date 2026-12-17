"""MEMTO official probe handoff.

The retained Solver.test returns classification metrics rather than continuous
anomaly scores. A faithful dynamic comparison requires an upstream continuous
score interface, CUDA, sufficient independent training data, and an agreed
policy for incomplete test windows. Until these are provided, fail explicitly
rather than return fabricated scores or compare against the adapter itself.
"""


def score(module, probe):
    """Report why the retained official solver cannot yet supply probe scores."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Official MEMTO probe requires CUDA: the retained memory module uses .cuda()."
        )
    if "train" not in probe:
        raise ValueError(
            "Official MEMTO probe requires an independent training series long enough "
            "to provide validation and K-means windows."
        )
    raise NotImplementedError(
        "Official MEMTO Solver.test returns classification metrics, not continuous "
        "anomaly scores; expose its test energy and define incomplete-window "
        "alignment before running the dynamic fidelity comparison."
    )
