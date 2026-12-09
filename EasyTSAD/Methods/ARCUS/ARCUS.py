"""EasyTSAD adapter for the official ARCUS online detector."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


_UPSTREAM = Path(__file__).with_name("upstream")
if str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))
from ARCUS import ARCUS as _OfficialARCUS  # noqa: E402
from CKA import linear_CKA  # noqa: E402


class ARCUS(BaseMethod):
    """Online ARCUS with EasyTSAD train/test lifecycle integration."""

    def __init__(self, params):
        defaults = dict(model_type="RAPP", inf_type="ADP", seed=10,
                        batch_size=512, min_batch_size=32, init_epoch=5,
                        intm_epoch=1, hidden_dim=24, layer_num=3,
                        RSRAE_hidden_layer_size=[32, 64, 128],
                        learning_rate=1e-4, reliability_thred=0.95,
                        similarity_thred=0.80)
        defaults.update(params or {})
        self.params = defaults
        self._arcus = None
        self._scores = None
        self._features = None
        tf.keras.backend.set_floatx("float64")
        tf.random.set_seed(int(defaults["seed"]))
        np.random.seed(int(defaults["seed"]))

    @staticmethod
    def _values(values, features=None):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("ARCUS requires a time-by-feature numeric array")
        if features is not None and values.shape[1] != features:
            raise ValueError("ARCUS requires the same channel count in train and test")
        if not np.isfinite(values).all():
            raise ValueError("ARCUS requires finite input values")
        return values

    def _make_engine(self, features):
        p = self.params
        args = SimpleNamespace(**p)
        args.input_dim = int(features)
        args.intrinsic_size = int(p.get("intrinsic_size", p["hidden_dim"]))
        args.reliability_thred = p["reliability_thred"]
        args.similarity_thred = p["similarity_thred"]
        self._arcus = _OfficialARCUS(args)
        return self._arcus

    def _train_model(self, model, x_inp, epochs, stage):
        """Official _train_model with completed minibatch reporting."""
        p = self.params
        iterations = int(int(p["batch_size"]) / int(p["min_batch_size"]))
        if iterations < 1:
            raise ValueError("batch_size must be at least min_batch_size")
        report_progress("ARCUS fitting start", unit="call", device="tensorflow",
                        epoch=0, epochs=int(epochs))
        losses = []
        for epoch in range(1, int(epochs) + 1):
            for iteration in progress_iter(
                range(iterations), stage, unit="minibatch", total=iterations,
                device="tensorflow", epoch=epoch, epochs=int(epochs)
            ):
                del iteration
                minibatch = tf.random.shuffle(x_inp)[:int(p["min_batch_size"])]
                losses.append(model.train_step(minibatch).numpy())
        report_progress("ARCUS fitting inference start", unit="call", device="tensorflow",
                        epoch=int(epochs), epochs=int(epochs))
        temp_scores = model.inference_step(x_inp)
        report_progress("ARCUS fitting inference complete", unit="call", device="tensorflow",
                        epoch=int(epochs), epochs=int(epochs))
        model.last_mean_score = np.mean(temp_scores)
        model.last_max_score = np.max(temp_scores)
        model.last_min_score = np.min(temp_scores)
        model.num_batch += 1
        return losses

    def _merge_models(self, model1, model2):
        return self._arcus._merge_models(model1, model2)

    def _reduce_models(self, x_inp):
        pool = self._arcus.model_pool
        if len(pool) < 2:
            return
        latents = [model.get_latent(x_inp).numpy() for model in pool]
        best = (0.0, None)
        for idx in range(len(latents) - 1):
            similarity = linear_CKA(latents[idx], latents[-1])
            if similarity > best[0]:
                best = (similarity, idx)
        if best[1] is not None and best[0] >= self.params["similarity_thred"]:
            target = self._merge_models(pool[best[1]], pool[-1])
            self._train_model(target, x_inp, int(self.params["intm_epoch"]),
                              "ARCUS merge minibatch")
            old = pool[best[1]]
            pool[-1] = target
            if old is not target:
                pool.remove(old)

    def _score_batch(self, x_inp):
        engine = self._arcus
        report_progress("ARCUS scoring call start", unit="call", device="tensorflow")
        if engine._inf_type == "INC":
            scores = engine.model_pool[0].inference_step(x_inp)
        else:
            raw, reliabilities = [], []
            for model in engine.model_pool:
                current = model.inference_step(x_inp)
                raw.append(current)
                current_mean = np.mean(current)
                current_min, current_max = np.min(current), np.max(current)
                min_score = min(current_min, model.last_min_score)
                max_score = max(current_max, model.last_max_score)
                gap = abs(current_mean - model.last_mean_score)
                denominator = (2 / engine._batch_size) * (max_score - min_score) ** 2
                if denominator == 0:
                    raise ValueError("ARCUS ADP reliability is undefined for a constant batch")
                reliabilities.append(np.round(np.exp(-2 * gap * gap / denominator), 4))
            current_index = reliabilities.index(max(reliabilities))
            engine._current_model = engine.model_pool[current_index]
            weighted = []
            for current, weight in zip(raw, reliabilities):
                std = np.std(current)
                if std == 0:
                    raise ValueError("ARCUS ADP score standardization is undefined for a constant batch")
                weighted.append((current - np.mean(current)) / std * weight)
            scores = tf.reduce_sum(weighted, axis=0).numpy()
        report_progress("ARCUS scoring call complete", unit="call", device="tensorflow")
        scores = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(scores).all():
            raise ValueError("ARCUS produced nonfinite anomaly scores")
        return scores

    def _process(self, values, *, training):
        engine = self._arcus
        batches = range(0, len(values), int(self.params["batch_size"]))
        total = (len(values) + int(self.params["batch_size"]) - 1) // int(self.params["batch_size"])
        output = []
        for batch_index, start in enumerate(progress_iter(
            batches, "ARCUS training stream" if training else "ARCUS test scoring",
            unit="batch", total=total, device="tensorflow"
        )):
            x_inp = tf.convert_to_tensor(values[start:start + int(self.params["batch_size"])], dtype=tf.float64)
            if training and batch_index == 0:
                self._train_model(engine.model_pool[0], x_inp, int(self.params["init_epoch"]),
                                  "ARCUS initial minibatch")
            output.append(self._score_batch(x_inp))
            if engine._inf_type == "ADP":
                report_progress("ARCUS drift scoring start", unit="call", device="tensorflow")
                reliabilities = []
                for model in engine.model_pool:
                    current = model.inference_step(x_inp)
                    denominator = (2 / engine._batch_size) * (max(np.max(current), model.last_max_score) - min(np.min(current), model.last_min_score)) ** 2
                    if denominator == 0:
                        raise ValueError("ARCUS drift reliability is undefined for a constant batch")
                    reliabilities.append(np.round(np.exp(-2 * (np.mean(current) - model.last_mean_score) ** 2 / denominator), 4))
                report_progress("ARCUS drift scoring complete", unit="call", device="tensorflow")
                drift = 1 - np.prod([1 - r for r in reliabilities]) < engine._reliability_thred
            else:
                drift = False
            if drift:
                report_progress("ARCUS adaptation start", unit="call", device="tensorflow")
                new_model = engine._model_generator.init_model()
                self._train_model(new_model, x_inp, int(self.params["init_epoch"]), "ARCUS drift minibatch")
                engine.model_pool.append(new_model)
                self._reduce_models(x_inp)
                report_progress("ARCUS adaptation complete", unit="call", device="tensorflow")
            else:
                current_model = getattr(engine, "_current_model", engine.model_pool[0])
                self._train_model(current_model, x_inp, int(self.params["intm_epoch"]),
                                  "ARCUS update minibatch")
        return np.concatenate(output) if output else np.empty(0, dtype=np.float64)

    def train_valid_phase(self, tsTrain):
        values = self._values(tsTrain.train)
        if len(values) == 0:
            raise ValueError("ARCUS requires at least one training observation")
        self._features = values.shape[1]
        engine = self._make_engine(self._features)
        engine.model_pool = [engine._model_generator.init_model()]
        report_progress("ARCUS training stream start", unit="call", device="tensorflow")
        self._process(values, training=True)
        report_progress("ARCUS training stream complete", unit="call", device="tensorflow")

    def test_phase(self, tsData):
        if self._arcus is None:
            raise RuntimeError("Train ARCUS before scoring")
        values = self._values(tsData.test, self._features)
        report_progress("ARCUS test scoring start", unit="call", device="tensorflow")
        self._scores = self._process(values, training=False)
        report_progress("ARCUS test scoring complete", unit="call", device="tensorflow")

    def anomaly_score(self):
        if self._scores is None:
            raise RuntimeError("ARCUS has not produced test scores")
        return self._scores
