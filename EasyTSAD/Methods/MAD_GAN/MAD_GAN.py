"""EasyTSAD adapter for MAD-GAN (Li et al., 2019)."""
from __future__ import annotations

import ctypes
from pathlib import Path
import sysconfig

# TensorFlow 2.15 uses cuDNN 8; Torch in this method environment uses cuDNN 9.
# Load the method-local CUDA libraries before TensorFlow discovers GPU devices.
_CUDA_LIBRARIES = []
_nvidia = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
_cuda_dependencies = (
    ("cuda_runtime", "libcudart.so.12"), ("cuda_nvrtc", "libnvrtc.so.12"),
    ("cublas", "libcublasLt.so.12"), ("cublas", "libcublas.so.12"),
    ("cufft", "libcufft.so.11"), ("curand", "libcurand.so.10"),
    ("nvjitlink", "libnvJitLink.so.12"), ("cusparse", "libcusparse.so.12"),
    ("cusolver", "libcusolver.so.11"),
)
_cudnn = Path(__file__).resolve().parent / "environment" / "cudnn8" / "lib"
if _cudnn.is_dir():
    for _directory, _name in _cuda_dependencies:
        _CUDA_LIBRARIES.append(ctypes.CDLL(str(_nvidia / _directory / "lib" / _name), mode=ctypes.RTLD_GLOBAL))
    for _name in ("libcudnn.so.8", "libcudnn_ops_infer.so.8", "libcudnn_ops_train.so.8",
                  "libcudnn_cnn_infer.so.8", "libcudnn_cnn_train.so.8",
                  "libcudnn_adv_infer.so.8", "libcudnn_adv_train.so.8"):
        _CUDA_LIBRARIES.append(ctypes.CDLL(str(_cudnn / _name), mode=ctypes.RTLD_GLOBAL))

import numpy as np
import tensorflow as tf
from sklearn.decomposition import PCA

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


class MAD_GAN(BaseMethod):
    def __init__(self, params: dict):
        super().__init__()
        p = self.params = dict(params)
        self.seq_length = int(p.get("seq_length", 30)); self.seq_step = int(p.get("seq_step", 10))
        self.latent_dim = int(p.get("latent_dim", 15)); self.hidden_g = int(p.get("hidden_units_g", 100))
        self.hidden_d = int(p.get("hidden_units_d", 100)); self.batch_size = int(p.get("batch_size", 500))
        self.epochs = int(p.get("num_epochs", 100)); self.d_rounds = int(p.get("D_rounds", 1))
        self.g_rounds = int(p.get("G_rounds", 3)); self.learning_rate = float(p.get("learning_rate", .1))
        self.reconstruction_weight = float(p.get("weight", .5))
        self.inversion_iterations = int(p.get("inversion_max_iterations", 1000))
        self.inversion_learning_rate = float(p.get("inversion_learning_rate", .1))
        self.shuffle = bool(p.get("shuffle", True)); self.generator = self.discriminator = None
        self.score = self.scaler_max = self.pca = None; self.input_features = self.n_features = None
        self.device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"

    @staticmethod
    def _array(values):
        x = np.asarray(values, dtype=np.float32)
        if x.ndim == 1: x = x[:, None]
        if x.ndim != 2 or not x.shape[1]:
            raise ValueError("MAD_GAN expects a time-by-channel numeric array")
        if not np.isfinite(x).all(): raise ValueError("MAD_GAN input contains nonfinite values")
        return np.ascontiguousarray(x)

    def _fit_transform(self, values):
        x = self._array(values)
        if x.shape[1] != self.input_features:
            raise ValueError("MAD_GAN input channel count differs from training")
        z = 2.0 * x / self.scaler_max - 1.0
        if self.pca is not None: z = self.pca.transform(z)
        return np.ascontiguousarray(z, dtype=np.float32)

    def _windows(self, values):
        if len(values) < self.seq_length:
            raise ValueError("MAD_GAN data length must be at least seq_length")
        count = 1 + (len(values) - self.seq_length) // self.seq_step
        return np.stack([values[i*self.seq_step:i*self.seq_step+self.seq_length] for i in range(count)]).astype(np.float32)

    def _make_models(self):
        zi = tf.keras.Input((self.seq_length, self.latent_dim))
        zg = tf.keras.layers.LSTM(self.hidden_g, return_sequences=True, name="generator_lstm")(zi)
        self.generator = tf.keras.Model(zi, tf.keras.layers.Dense(self.n_features, activation="tanh", name="generator_output")(zg), name="generator")
        xi = tf.keras.Input((self.seq_length, self.n_features))
        xd = tf.keras.layers.LSTM(self.hidden_d, return_sequences=True, name="discriminator_lstm")(xi)
        self.discriminator = tf.keras.Model(xi, tf.keras.layers.Dense(1, activation="sigmoid", name="discriminator_output")(xd), name="discriminator")
        self.d_optimizer = tf.keras.optimizers.SGD(learning_rate=self.learning_rate)
        self.g_optimizer = tf.keras.optimizers.Adam()

    def _train_batch(self, real):
        if self.device == "GPU":
            import torch
            # Share the actual training batch with TensorFlow without a GPU-to-host copy.
            batch = torch.as_tensor(real, dtype=torch.float32, device="cuda").contiguous()
            real = tf.experimental.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(batch))
        else:
            real = tf.convert_to_tensor(real, tf.float32)
        for _ in range(self.d_rounds):
            noise = tf.random.normal((len(real), self.seq_length, self.latent_dim))
            with tf.GradientTape() as tape:
                fake = self.generator(noise, training=True)
                rp, fp = self.discriminator(real, training=True), self.discriminator(fake, training=True)
                loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.ones_like(rp), rp)) + tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.zeros_like(fp), fp))
            self.d_optimizer.apply_gradients(zip(tape.gradient(loss, self.discriminator.trainable_variables), self.discriminator.trainable_variables))
        for _ in range(self.g_rounds):
            noise = tf.random.normal((len(real), self.seq_length, self.latent_dim))
            with tf.GradientTape() as tape:
                fake = self.generator(noise, training=True); fp = self.discriminator(fake, training=True)
                loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.ones_like(fp), fp))
            self.g_optimizer.apply_gradients(zip(tape.gradient(loss, self.generator.trainable_variables), self.generator.trainable_variables))

    def train_valid_phase(self, tsTrain):
        train = self._array(tsTrain.train); self.input_features = train.shape[1]
        if min(self.seq_length, self.seq_step, self.batch_size) < 1: raise ValueError("MAD_GAN window and batch parameters must be positive")
        maxima = np.max(np.abs(train), axis=0); self.scaler_max = np.where(maxima > 0, maxima, 1).astype(np.float32)
        components = self.params.get("pca_components")
        if components is not None and int(components) < self.input_features:
            self.pca = PCA(n_components=int(components), svd_solver="full").fit(2.0 * train / self.scaler_max - 1.0)
        train = self._fit_transform(train); self.n_features = train.shape[1]
        windows = self._windows(train); self._make_models()
        batches = max(1, int(np.ceil(len(windows) / self.batch_size)))
        for epoch in range(1, self.epochs + 1):
            order = np.arange(len(windows))
            if self.shuffle: np.random.shuffle(order)
            for batch_no, start in enumerate(range(0, len(order), self.batch_size), 1):
                self._train_batch(windows[order[start:start+self.batch_size]])
                report_progress("fit", unit="batch", completed=batch_no, total=batches, epoch=epoch, epochs=self.epochs, device=self.device)

    def _invert_and_score(self, windows):
        scores = np.empty(len(windows), np.float32); inv_batch = max(1, int(self.params.get("inversion_batch_size", 32)))
        batches = int(np.ceil(len(windows) / inv_batch)); rw = np.float32(self.reconstruction_weight)
        for batch_no, start in enumerate(range(0, len(windows), inv_batch), 1):
            target = tf.convert_to_tensor(windows[start:start+inv_batch], tf.float32)
            z = tf.Variable(tf.random.normal((len(target), self.seq_length, self.latent_dim)))
            opt = tf.keras.optimizers.Adam(learning_rate=self.inversion_learning_rate)
            for _ in progress_iter(range(self.inversion_iterations), "invert", unit="iteration", total=self.inversion_iterations, device=self.device):
                with tf.GradientTape() as tape:
                    generated = self.generator(z, training=False); residual = tf.reduce_mean(tf.abs(generated-target), axis=(1,2))
                    loss = tf.reduce_mean(residual)
                opt.apply_gradients([(tape.gradient(loss, z), z)])
            generated = self.generator(z, training=False); residual = tf.reduce_mean(tf.abs(generated-target), axis=2)
            probability = self.discriminator(target, training=False)[:, :, 0]
            scores[start:start+len(target)] = tf.reduce_mean((1-rw)*residual + rw*(1-probability), axis=1).numpy()
            report_progress("score_windows", unit="batch", completed=batch_no, total=batches, device=self.device)
        return scores

    def test_phase(self, tsData):
        if self.generator is None: raise RuntimeError("MAD_GAN must be trained before scoring")
        values = self._fit_transform(tsData.test); windows = self._windows(values)
        window_scores = self._invert_and_score(windows); total = len(values)
        sums = np.zeros(total, np.float64); counts = np.zeros(total, np.int64)
        for i, value in enumerate(window_scores):
            left = i*self.seq_step; sums[left:left+self.seq_length] += value; counts[left:left+self.seq_length] += 1
        covered = counts > 0; scores = np.empty(total, np.float32); scores[covered] = (sums[covered]/counts[covered]).astype(np.float32)
        scores[~covered] = float(scores[np.flatnonzero(covered)[-1]])
        self.score = np.nan_to_num(scores, nan=0., posinf=0., neginf=0.)
        report_progress("score", unit="timestamp", completed=total, total=total, device=self.device)

    def anomaly_score(self):
        if self.score is None: raise RuntimeError("MAD_GAN has not produced anomaly scores")
        return np.asarray(self.score)
