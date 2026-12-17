"""Bridge the deterministic gate input to the retained official scripts.

The controller must load the bound model with its upstream models package context.
The scripts own training and reconstruction; this bridge only supplies CSVs and
captures the continuous scores before label-dependent evaluation.
"""
from pathlib import Path
import importlib
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


def score(module, probe):
    src = str(Path(module.__file__).resolve().parent.parent)
    sys.path.insert(0, src)
    try:
        # Use the exact model supplied by the controller in both official scripts.
        importlib.import_module("models")
        with patch.dict(sys.modules, {"models.KAD_Disformer": module}):
            train_script = importlib.import_module("train")
            test_script = importlib.import_module("test")
            train_script.KAD_Disformer = module.KAD_Disformer
            test_script.KAD_Disformer = module.KAD_Disformer

            class ScoresCaptured(Exception):
                pass

            captured = {}

            def capture(labels, scores, delay):
                captured["scores"] = np.asarray(scores)
                raise ScoresCaptured()

            class NoPlot:
                def add_trace(self, *args, **kwargs): pass
                def update_layout(self, *args, **kwargs): pass
                def update_yaxes(self, *args, **kwargs): pass
                def update_xaxes(self, *args, **kwargs): pass
                def write_html(self, *args, **kwargs): pass

            values = np.asarray(probe["values"])
            training = np.asarray(probe.get("train", probe["values"]))
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                train_path, test_path = root / "train.csv", root / "test.csv"
                pd.DataFrame({"value": training}).to_csv(train_path, index=False)
                pd.DataFrame({"value": values, "label": np.zeros(len(values), dtype=int)}).to_csv(test_path, index=False)
                common = dict(heads=4, d_model=64, patch_size=20, dropout=0.0,
                              forward_expansion=1, encoder_num_layers=1,
                              decoder_num_layers=2, device="cpu", win_len=20,
                              seq_len=100, batch_size=256)
                train_script.main(SimpleNamespace(**common, data_path=str(train_path),
                    seq_stride=10, epochs=10, lr=0.001, lr_step_size=5,
                    seed=2022, checkpoint_dir=str(root), save_every=5))
                args = SimpleNamespace(**common, data_path=str(test_path), seq_stride=1,
                    model_path=str(root / "model_final.pth"),
                    output_plot_path=str(root / "plot.html"), delay=10)
                with patch.object(test_script, "make_subplots", return_value=NoPlot()), \
                     patch.object(test_script, "f1_score_with_point_adjust", side_effect=capture):
                    try:
                        test_script.main(args)
                    except ScoresCaptured:
                        pass
                return captured["scores"]
    finally:
        sys.path.remove(src)
