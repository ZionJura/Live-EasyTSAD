"""EasyTSAD method package for CANDI."""

import copy

import numpy as np
import torch

from .CANDI import CANDI, _as_1d, _as_2d, _CANDIAdapter, SANA, construct_optimizer
from .finite_checks import install as _install_finite_checks

_prepare_original = CANDI._prepare


def _prepare_with_curve_width(self, curve):
    """Configure the model for the actual feature count of this curve."""
    train = _as_2d(getattr(curve, "train"))
    test = _as_2d(getattr(curve, "test"))
    if train.shape[1] != test.shape[1]:
        raise ValueError(
            "CANDI train and test feature counts must match "
            f"(train={train.shape[1]}, test={test.shape[1]})."
        )
    self.cfg.DATA.N_VAR = train.shape[1]
    return _prepare_original(self, curve)


CANDI._prepare = _prepare_with_curve_width
_install_finite_checks(CANDI)


def _adapter_init_with_stable_covariance(self, cfg, model, thresholder, device, **kwargs):
    """Initialize CANDI with a regularized validation covariance."""
    self.cfg = copy.deepcopy(cfg)
    self.cfg.SOLVER = self.cfg.TEST.TTA.SOLVER
    self.model = model
    self.thresholder = thresholder
    self.device = device
    self.iter = 0
    self.n_adapt = 0

    if self.cfg.TEST.TTA.CANDI.USE_SANA:
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.sana_in = SANA(cfg).to(device)
        for param in self.model.sana_in.parameters():
            param.requires_grad = True
        self.model.sana_out = SANA(cfg).to(device)
        for param in self.model.sana_out.parameters():
            param.requires_grad = True
    else:
        for param in self.model.parameters():
            param.requires_grad = True
    self.optimizer = construct_optimizer(self.model, self.cfg)

    self.val_scores = _as_1d(kwargs["val_scores"])
    self.val_inputs = kwargs["val_inputs"]
    self.test_labels = _as_1d(kwargs["test_labels"])
    self.val_representations = self.model.get_representations(self.val_inputs)
    if not torch.isfinite(self.val_representations).all():
        raise ValueError("CANDI validation representations contain non-finite values")
    self.val_representations_mean = torch.mean(self.val_representations, dim=0)
    cov = torch.atleast_2d(torch.cov(self.val_representations.T))
    cov = torch.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    # Scale the ridge to the covariance while retaining its dtype and device.
    scale = cov.diagonal().abs().mean().clamp(min=1.0)
    ridge = scale * (10 * torch.finfo(cov.dtype).eps)
    self.val_representations_cov = cov + torch.eye(
        cov.shape[0], dtype=cov.dtype, device=cov.device
    ) * ridge
    try:
        inverse = torch.linalg.pinv(self.val_representations_cov)
        if not torch.isfinite(inverse).all():
            raise RuntimeError("non-finite covariance pseudoinverse")
    except RuntimeError:
        # A diagonal precision matrix is finite even if SVD fails again.
        diagonal = self.val_representations_cov.diagonal().clamp(min=ridge)
        inverse = torch.diag(diagonal.reciprocal())
    self.representations_cov_inv = inverse

    topk = int(len(self.val_scores) * self.cfg.TEST.THRESHOLD.ANOMALY_RATIO / 100)
    self.topk = max(min(topk, len(self.val_scores)), 1)
    topk_indices = np.argpartition(self.val_scores, -self.topk)[-self.topk:]
    self.topk_scores = self.val_scores[topk_indices]
    self.topk_inputs = self.val_inputs[topk_indices]
    self.topk_representations = self.val_representations[topk_indices]
    self.q1 = np.percentile(self.val_scores, 25)
    self.q3 = np.percentile(self.val_scores, 75)
    moderate_mask = (self.val_scores > self.q1) & (self.val_scores < self.q3)
    moderate_indices = np.where(moderate_mask)[0]
    self.moderate_scores = self.val_scores[moderate_indices]
    self.moderate_inputs = self.val_inputs[moderate_indices]
    self.moderate_representations = self.val_representations[moderate_indices]
    self.samples_to_adapt_hard = []
    self.n_samples_to_adapt_hard = 0
    self.total_samples_to_adapt_hard = 0
    self.total_anomalies_in_hard = 0
    self.samples_to_adapt_moderate = []
    self.n_samples_to_adapt_moderate = 0
    self.total_samples_to_adapt_moderate = 0
    self.total_anomalies_in_moderate = 0
    self.chi2_quantile = float(getattr(self.cfg.TEST.TTA, "FPM_CHI2_QUANTILE", 0.05))


_CANDIAdapter.__init__ = _adapter_init_with_stable_covariance

__all__ = ["CANDI"]
