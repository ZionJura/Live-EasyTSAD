"""EasyTSAD adapter for the official Orion TadGAN primitive."""
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress

# The primitive uses absolute ``orion`` imports, while Orion's top-level package
# eagerly imports unrelated application modules.  Expose only the bundled
# package path and load the selected official primitive.
_UPSTREAM_ORION = Path(__file__).parent / "upstream" / "orion"
if "orion" not in sys.modules:
    _orion = types.ModuleType("orion")
    _orion.__path__ = [str(_UPSTREAM_ORION)]
    sys.modules["orion"] = _orion
_tadgan = importlib.import_module("orion.primitives.tadgan")
_UpstreamTadGAN = _tadgan.TadGAN
score_anomalies = _tadgan.score_anomalies


class _ProgressTadGAN(_UpstreamTadGAN):
    """Upstream training loop with callbacks at its real work boundaries."""

    def _fit(self, data):
        X_train, y_train = data
        minibatch_size = self.batch_size * self.iterations_critic
        num_minibatch = X_train.shape[0] // minibatch_size
        if num_minibatch < 1:
            raise ValueError(
                "TadGAN needs at least batch_size * iterations_critic training windows"
            )
        z_shape = (self.batch_size, self.latent_shape[0], self.latent_shape[1])
        import tensorflow as tf

        fake = tf.ones((self.batch_size, 1), dtype=tf.float64)
        real = -tf.ones((self.batch_size, 1), dtype=tf.float64)
        indices = np.arange(X_train.shape[0])

        for epoch in range(1, self.epochs + 1):
            if self.shuffle:
                np.random.shuffle(indices)
            x_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            epoch_cx_loss, epoch_cz_loss, epoch_eg_loss = [], [], []

            batches = progress_iter(
                range(num_minibatch), "fit", unit="batch", total=num_minibatch,
                epoch=epoch, epochs=self.epochs,
            )
            for i in batches:
                x_minibatch = x_shuffled[
                    i * minibatch_size:(i + 1) * minibatch_size
                ]
                y_minibatch = y_shuffled[
                    i * minibatch_size:(i + 1) * minibatch_size
                ]
                critic_steps = progress_iter(
                    range(self.iterations_critic), "critic", unit="iteration",
                    total=self.iterations_critic, epoch=epoch, epochs=self.epochs,
                )
                for j in critic_steps:
                    x = x_minibatch[j * self.batch_size:(j + 1) * self.batch_size]
                    y = y_minibatch[j * self.batch_size:(j + 1) * self.batch_size]
                    z = tf.random.normal(shape=z_shape, dtype=tf.float64)
                    epoch_cx_loss.append(
                        self.critic_x_model.train_on_batch([y, z], [real, fake, y])
                    )
                    epoch_cz_loss.append(
                        self.critic_z_model.train_on_batch([x, z], [real, fake, z])
                    )
                epoch_eg_loss.append(
                    self.encoder_generator_model.train_on_batch([x, z], [real, real, y])
                )

            epoch_cx_loss = np.round(np.mean(np.array(epoch_cx_loss), axis=0), 4)
            epoch_cz_loss = np.round(np.mean(np.array(epoch_cz_loss), axis=0), 4)
            epoch_eg_loss = np.round(np.mean(np.array(epoch_eg_loss), axis=0), 4)
            if self.verbose:
                losses = self._format_losses(
                    [epoch_cx_loss, epoch_cz_loss, epoch_eg_loss]
                )
                print("Epoch: {}/{}, Losses: {}".format(epoch, self.epochs, losses))


def _series(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] != 1:
        raise ValueError("TadGAN supports only a univariate [time] or [time, 1] series")
    if values.shape[0] == 0:
        raise ValueError("TadGAN requires a non-empty time series")
    return values


def _windows(values, window):
    count = len(values) - window + 1
    if count < 1:
        raise ValueError("TadGAN requires at least window_size test points")
    starts = np.arange(count, dtype=np.int64)
    X = np.stack([values[i:i + window] for i in starts], axis=0)
    return X, starts


class TadGAN(BaseMethod):
    """EasyTSAD wrapper retaining Orion's verified TadGAN architecture."""

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.window_size = int(params.get("window_size", 100))
        self.batch_size = int(params.get("batch_size", 64))
        self.epochs = int(params.get("epochs", 35))
        self.iterations_critic = int(params.get("iterations_critic", 5))
        if min(self.window_size, self.batch_size, self.epochs, self.iterations_critic) < 1:
            raise ValueError("TadGAN window, batch size, epochs and critic iterations must be positive")
        self.model = None
        self.scores = None
        self.imputer = None
        self.scaler = None

    def _model(self):
        metadata_path = Path(__file__).parent / "upstream/orion/primitives/jsons/orion.primitives.tadgan.TadGAN.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        fixed = metadata["hyperparameters"]["fixed"]
        layers = {
            name: fixed[name]["default"]
            for name in ("layers_encoder", "layers_generator", "layers_critic_x", "layers_critic_z")
        }
        options = dict(
            layers, optimizer=self.params.get("optimizer", "tensorflow.keras.optimizers.Adam"),
            input_shape=(self.window_size, 1), target_shape=(self.window_size, 1),
            latent_dim=int(self.params.get("latent_dim", 20)),
            learning_rate=float(self.params.get("learning_rate", 0.0005)),
            epochs=self.epochs, batch_size=self.batch_size,
            iterations_critic=self.iterations_critic,
            shuffle=bool(self.params.get("shuffle", True)),
            detailed_losses=False, verbose=False,
            lstm_units=int(self.params.get("lstm_units", 100)),
            dense_units=int(self.params.get("dense_units", 20)),
        )
        return _ProgressTadGAN(**options)

    def train_valid_phase(self, tsTrain):
        train = _series(tsTrain.train)
        report_progress("fit_preprocess", unit="stage", completed=0, total=1)
        self.imputer = SimpleImputer(strategy="mean")
        self.scaler = MinMaxScaler(
            feature_range=tuple(self.params.get("feature_range", (-1, 1)))
        )
        train = self.scaler.fit_transform(self.imputer.fit_transform(train))
        X, _ = _windows(train, self.window_size)
        report_progress("fit_preprocess", unit="stage", completed=1, total=1)
        self.model = self._model()
        report_progress("fit", unit="call", completed=0, total=1, epoch=0, epochs=self.epochs)
        self.model.fit(X, X.copy())
        report_progress("fit", unit="call", completed=1, total=1, epoch=self.epochs, epochs=self.epochs)
        self.scores = None

    def test_phase(self, tsData):
        if self.model is None or self.imputer is None or self.scaler is None:
            raise RuntimeError("TadGAN must be fitted before test_phase")
        test = _series(tsData.test)
        test = self.scaler.transform(self.imputer.transform(test))
        X, index = _windows(test, self.window_size)
        y = X.copy()
        report_progress("predict", unit="call", completed=0, total=1)
        y_hat, critic = self.model.predict(X, y)
        report_progress("predict", unit="call", completed=1, total=1)
        smooth_window = max(1, int(X.shape[0] * 0.01))
        report_progress("score_anomalies", unit="call", completed=0, total=1)
        scores, _, _, _ = score_anomalies(
            y, y_hat, critic, index,
            score_window=int(self.params.get("score_window", 10)),
            critic_smooth_window=smooth_window,
            error_smooth_window=smooth_window,
            smooth=bool(self.params.get("smooth", True)),
            rec_error_type=self.params.get("rec_error_type", "dtw"),
            comb=self.params.get("comb", "mult"),
            lambda_rec=float(self.params.get("lambda_rec", 0.5)),
        )
        report_progress("score_anomalies", unit="call", completed=1, total=1)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if len(scores) != len(tsData.test) or not np.isfinite(scores).all():
            raise ValueError("TadGAN scoring produced nonfinite or misaligned scores")
        self.scores = scores

    def anomaly_score(self):
        if self.scores is None:
            raise RuntimeError("TadGAN has no test scores; run test_phase first")
        return self.scores
