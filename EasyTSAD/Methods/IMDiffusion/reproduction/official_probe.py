"""Bind the array adapter to the retained official model for probe scoring.

The network and diffusion implementation come from the supplied upstream module.
The adapter supplies array windowing, training, and full-length score alignment.
"""
from types import SimpleNamespace

import numpy as np

from EasyTSAD.Methods.IMDiffusion.IMDiffusion import IMDiffusion


def score(module, probe):
    class BoundIMDiffusion(IMDiffusion):
        def _make_model(self, channels):
            config = {
                "diffusion": {
                    "layers": 4, "channels": 64, "nheads": 8,
                    "diffusion_embedding_dim": 128, "beta_start": 0.0001,
                    "beta_end": 0.5, "num_steps": 50, "schedule": "quad",
                },
                "model": {
                    "is_unconditional": True, "timeemb": 128,
                    "featureemb": 16, "target_strategy": "random",
                },
            }
            return module.CSDI_Physio(config, self.device, target_dim=channels,
                                      ratio=self.scale and 0.7).to(self.device)

    detector = BoundIMDiffusion(dict(probe.get("params", {})))
    detector.train_valid_phase(SimpleNamespace(train=np.asarray(probe["train"])))
    detector.test_phase(SimpleNamespace(test=np.asarray(probe["values"])))
    return detector.anomaly_score()
