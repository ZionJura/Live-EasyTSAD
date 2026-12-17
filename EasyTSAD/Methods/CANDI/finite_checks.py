"""Finite-value checks for CANDI preprocessing and pretraining."""

import numpy as np
import torch


class _UnstablePretraining(FloatingPointError):
    """A reconstruction or update cannot safely be used for pretraining."""


def install(CANDI):
    prepare = CANDI._prepare
    pretrain = CANDI._pretrain
    scores_over = CANDI._scores_over

    def checked_prepare(self, curve):
        result = prepare(self, curve)
        for name in ("_train_set", "_val_set", "_test_set"):
            data = getattr(self, name).data
            # Windows are converted to float32 by _WindowSet.
            if not np.isfinite(data).all() or np.any(np.abs(data) > np.finfo(np.float32).max):
                raise ValueError(f"CANDI {name} contains non-finite or float32-overflowing values")
        return result

    def checked_pretrain(self):
        # Retain the last state known to have finite parameters.  The snapshot
        # precedes each update so an overflowing optimizer step can be undone.
        last_finite = None

        def snapshot():
            return {name: value.detach().clone() for name, value in self.model.state_dict().items()}

        def check_forward(_module, inputs, output):
            nonlocal last_finite
            if not torch.isfinite(inputs[0]).all():
                raise FloatingPointError("CANDI pretraining inputs are non-finite")
            if any(not torch.isfinite(p).all() for p in self.model.parameters()):
                raise _UnstablePretraining("CANDI pretraining update produced non-finite parameters")
            if not torch.isfinite(output).all():
                raise _UnstablePretraining("CANDI pretraining reconstruction is non-finite")
            if not torch.isfinite(torch.nn.functional.mse_loss(output, inputs[0])):
                raise _UnstablePretraining("CANDI pretraining loss is non-finite")
            last_finite = snapshot()

        def check_gradient(grad):
            if not torch.isfinite(grad).all():
                raise _UnstablePretraining("CANDI pretraining gradient is non-finite")
            return grad

        if any(not torch.isfinite(p).all() for p in self.model.parameters()):
            raise FloatingPointError("CANDI initial parameters are non-finite")
        last_finite = snapshot()
        handles = [self.model.register_forward_hook(check_forward)]
        handles += [p.register_hook(check_gradient) for p in self.model.parameters() if p.requires_grad]
        try:
            try:
                result = pretrain(self)
                if any(not torch.isfinite(p).all() for p in self.model.parameters()):
                    raise _UnstablePretraining("CANDI pretraining update produced non-finite parameters")
                return result
            except _UnstablePretraining:
                self.model.load_state_dict(last_finite)
                self.model.eval()
                return None
        finally:
            for handle in handles:
                handle.remove()

    def checked_scores(self, window_set, batch_size, collect_inputs=False):
        result = scores_over(self, window_set, batch_size, collect_inputs)
        if not np.isfinite(result[0]).all():
            raise FloatingPointError("CANDI reconstruction scores are non-finite")
        return result

    CANDI._prepare = checked_prepare
    CANDI._pretrain = checked_pretrain
    CANDI._scores_over = checked_scores
