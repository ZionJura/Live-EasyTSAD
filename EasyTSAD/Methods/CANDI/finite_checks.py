"""Finite-value checks for CANDI preprocessing and pretraining."""

import numpy as np
import torch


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
        def check_forward(_module, inputs, output):
            if not torch.isfinite(inputs[0]).all():
                raise FloatingPointError("CANDI pretraining inputs are non-finite")
            if not torch.isfinite(output).all():
                raise FloatingPointError("CANDI pretraining reconstruction is non-finite")
            # The upstream loss is mean squared error in the same dtype.
            if not torch.isfinite(torch.nn.functional.mse_loss(output, inputs[0])):
                raise FloatingPointError("CANDI pretraining loss is non-finite")

        def check_gradient(grad):
            if not torch.isfinite(grad).all():
                raise FloatingPointError("CANDI pretraining gradient is non-finite")
            return grad

        handles = [self.model.register_forward_hook(check_forward)]
        handles += [p.register_hook(check_gradient) for p in self.model.parameters() if p.requires_grad]
        try:
            result = pretrain(self)
            if any(not torch.isfinite(p).all() for p in self.model.parameters()):
                raise FloatingPointError("CANDI pretrained parameters are non-finite")
            return result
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
