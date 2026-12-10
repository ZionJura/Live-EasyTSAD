"""Exercise the real Naive schema against a synthetic deterministic adapter."""
import threading
from types import SimpleNamespace

import numpy as np

import EasyTSAD.Controller  # initializes the package in the pipeline's import order
from EasyTSAD.Methods import BaseMethodMeta
from EasyTSAD.TrainingSchema.Naive import Naive


def test_parallel_curves_match_serial_scores(tmp_path, monkeypatch):
    overlap = threading.Barrier(2)
    settings = {"lr": .04, "epochs": 8, "window": 11, "batch_size": 3, "seed": 17}

    class Synthetic:
        curve_independent = True

        def __init__(self, config):
            assert config == settings

        def param_statistic(self, path):
            pass

        def train_valid_phase(self, curve):
            if self.parallel:
                overlap.wait(timeout=2)

        def test_phase(self, curve):
            self.score = curve * 2 + 1

        def anomaly_score(self):
            return self.score

    monkeypatch.setitem(BaseMethodMeta.registry, "Synthetic", Synthetic)
    paths = SimpleNamespace(
        get_score_path=lambda m, s, d, c: str(tmp_path / (c + ".npy")),
        get_rt_statistic_path=lambda *args: str(tmp_path / "stats"),
        get_rt_time_path=lambda *args: str(tmp_path / "time.json"),
    )
    schema = object.__new__(Naive)
    from EasyTSAD.Runtime.Timer import PerformanceTimer
    schema.method, schema.schema, schema.pm, schema.cfg = "Synthetic", "naive", paths, {}
    schema.logger = SimpleNamespace(info=lambda *args: None)
    schema.train_valid_timer, schema.test_timer = PerformanceTimer(), PerformanceTimer()
    data = {"Example": {"a": np.arange(3), "b": np.arange(4)}}
    events = []
    schema.observer = lambda event, dataset, curve, **details: events.append(curve) if event == "curve_scored" else None

    Synthetic.parallel = False
    schema.do_exp(data, settings)
    serial = {name: (tmp_path / (name + ".npy")).read_bytes() for name in ("a", "b")}
    Synthetic.parallel = True
    schema.curve_workers = 2
    schema.do_exp(data, settings)
    assert events == ["a", "b", "a", "b"]
    assert {name: (tmp_path / (name + ".npy")).read_bytes() for name in serial} == serial
