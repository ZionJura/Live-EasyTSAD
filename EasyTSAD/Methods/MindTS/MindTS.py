"""EasyTSAD adapter for the official time and text detector."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import BaseMethod
from ...Runtime.Progress import report_progress
from LiveLeaderBoard.pipeline.dataset_variants import file_sha256


class MindTS(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        self.revision = self.params.pop("model_revision")
        self.checksum = self.params.pop("model_weights_sha256")
        self.score = None

    def _load(self):
        snapshot = Path(os.environ.get(
            "EASYTSAD_MINDTS_MODEL_DIR", f"/tmp/easytsad-mindts-model-{os.getuid()}/{self.revision}"))
        files = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
        if any(not (snapshot / filename).is_file() for filename in files):
            from huggingface_hub import snapshot_download

            snapshot = Path(snapshot_download("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
                            revision=self.revision, allow_patterns=list(files), local_dir=snapshot))
        if file_sha256(snapshot / "model.safetensors") != self.checksum:
            raise ValueError(f"MindTS model weights do not match revision {self.revision}")
        sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream"))
        key = "MINDTS_CHECKPOINT_PATH"
        previous = os.environ.get(key)
        os.environ[key] = str(snapshot.resolve())
        try:
            from ts_benchmark.baselines.MindTS.MindTS import MindTS as UpstreamMindTS
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        return UpstreamMindTS(**self.params)

    @staticmethod
    def _frames(curve, split):
        signal = np.asarray(getattr(curve, split))
        text = np.asarray(getattr(curve, f"{split}_text"))
        time = np.asarray(getattr(curve, f"{split}_time"))
        if (signal.ndim not in (1, 2) or text.shape != (len(signal),)
                or time.shape != (len(signal),) or not np.all(np.diff(time) == 1)):
            raise ValueError(f"MindTS {split} requires text at every consecutive time point")
        dates = pd.to_datetime(time, unit="s")
        labels = np.asarray(getattr(curve, f"{split}_label"))
        if labels.shape != (len(signal),):
            raise ValueError(f"MindTS {split} labels must match all signal rows")
        return (pd.DataFrame(signal, columns=curve.info["columns"], index=dates),
                pd.DataFrame({"text": text}, index=dates), pd.DataFrame({"label": labels}, index=dates))

    def train_valid_phase(self, tsTrain):
        numerical, text, labels = self._frames(tsTrain, "train")
        if numerical.shape[1] != self.params["enc_in_time"]:
            raise ValueError("MindTS channel count does not match the official dataset configuration")
        report_progress("load_text_encoder")
        self.model = self._load()
        self.device = self.model.device
        self.model.progress = report_progress
        report_progress("fit_time_text")
        self.model.detect_multi_fit(numerical, text, labels)

    def test_phase(self, tsData):
        numerical, text, _ = self._frames(tsData, "test")
        report_progress("reconstruct_time_text")
        score, _ = self.model.detect_multi_score(numerical, text)
        score = np.asarray(score).reshape(-1)
        window = self.params["seq_len"]
        expected = len(numerical) // window * window
        if not expected or len(score) != expected:
            raise ValueError(f"MindTS returned {len(score)} scores for {expected} complete-window positions")
        # The upstream evaluator zero-pads the final uncovered positions.
        self.score = np.pad(score, (0, len(numerical) - len(score)))

    def anomaly_score(self):
        return self.score
