"""EasyTSAD adapter for the official InterFusion hierarchical VAE."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from .. import BaseMethod
from ...Runtime.Progress import report_progress

_DEFAULTS = {
    "window_length": 100, "z_dim": 3, "z2_dim": 13, "u_dim": 1,
    "output_shape": [25, 25, 50, 50, 100], "rnn_cell": "GRU",
    "rnn_hidden_units": 500, "posterior_flow_type": "rnvp",
    "posterior_flow_layers": 20, "use_prior_flow": False, "prior_flow_layers": 20,
    "l2_reg": 1e-4, "use_leaky_relu": False, "use_bidirectional_rnn": False,
    "use_self_attention": False, "unified_px_logstd": False, "dropout_feature": False,
    "logstd_min": -5.0, "logstd_max": 2.0, "connect_qz": True, "connect_pz": True,
    "batch_size": 100, "pretrain_max_epoch": 20, "max_epoch": 20,
    "initial_lr": 1e-3, "lr_anneal_factor": .5, "lr_anneal_epoch_freq": 10,
    "pretrain_lr_anneal_epoch_freq": 10, "early_stopping": True, "valid_portion": .3,
    "test_n_z": 100, "test_batch_size": 50, "anomaly_score_calculate_latency": 1,
}


def _array(value, name):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError(f"InterFusion {name} must have shape (time, channels) and be nonempty")
    if not np.isfinite(x).all():
        raise ValueError(f"InterFusion {name} must contain finite values")
    return x


def _windows(x, u, length):
    return (np.stack([x[i - length + 1:i + 1] for i in range(length, len(x) + 1)]),
            np.stack([u[i - length + 1:i + 1] for i in range(length, len(x) + 1)]))


def _batches(x, u, size):
    return [(x[i:i + size], u[i:i + size]) for i in range(0, len(x), size)]


class InterFusion(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.params = {**_DEFAULTS, **(params or {})}
        self.window_length = int(self.params["window_length"])
        self.batch_size = int(self.params["batch_size"])
        self.test_batch_size = int(self.params["test_batch_size"])
        if min(self.window_length, self.batch_size, self.test_batch_size) < 1:
            raise ValueError("InterFusion window and batch sizes must be positive")
        self._graph = self._session = self._score = self._scaler = None
        self._channels = None

    @staticmethod
    def _imports():
        root = str(Path(__file__).resolve().parent / "upstream")
        if root not in sys.path:
            sys.path.insert(0, root)
        try:
            tf = importlib.import_module("tensorflow")
            if hasattr(tf, "compat"):
                tf.compat.v1.disable_eager_execution()
                for name in ("placeholder", "Session", "variable_scope", "get_variable",
                             "global_variables", "trainable_variables", "variables_initializer",
                             "name_scope", "get_default_graph", "reset_default_graph",
                             "set_random_seed", "train", "layers", "losses", "nn"):
                    if not hasattr(tf, name) and hasattr(tf.compat.v1, name):
                        setattr(tf, name, getattr(tf.compat.v1, name))
            return tf, importlib.import_module(".upstream.algorithm.InterFusion", __package__)
        except Exception as exc:
            raise RuntimeError("InterFusion requires the controller-installed official TensorFlow/tfsnippet compatibility environment") from exc

    def _make_graph(self, channels):
        tf, model_mod = self._imports()
        tf.reset_default_graph()
        cfg = model_mod.ModelConfig()
        for key, value in self.params.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        cfg.x_dim = channels
        model = model_mod.MTSAD(cfg, scope="model")
        x = tf.placeholder(tf.float32, [None, self.window_length, channels], name="input_x")
        u = tf.placeholder(tf.float32, [None, self.window_length, int(self.params["u_dim"])], name="input_u")
        lr = tf.placeholder(tf.float32, (), name="learning_rate")
        training = tf.placeholder(tf.bool, (), name="is_training")
        train_mod = importlib.import_module(".upstream.algorithm.stack_train", __package__)
        pre_q = model.pretrain_q_net(x, is_training=training)
        pre_chain = pre_q.chain(model.pretrain_p_net, observed={"x": x}, is_training=training)
        pre_loss = tf.reduce_mean(pre_chain.vi.training.sgvb()) + tf.losses.get_regularization_loss()
        q = model.q_net(x, u=u, is_training=training)
        chain = q.chain(model.p_net, observed={"x": x}, u=u, is_training=training)
        metrics = train_mod.GraphNodes()
        full_loss = train_mod.sgvb_loss(chain.variational, chain.model, metrics) + tf.losses.get_regularization_loss()
        pre_op = tf.train.AdamOptimizer(lr).minimize(pre_loss)
        op = tf.train.AdamOptimizer(lr).minimize(full_loss)
        score, _, _ = model.get_score(x, x, u, n_z=int(self.params["test_n_z"]))
        self._graph = tf.get_default_graph()
        self._tf = SimpleNamespace(tf=tf, x=x, u=u, lr=lr, training=training,
                                   pre_loss=pre_loss, full_loss=full_loss,
                                   pre_op=pre_op, op=op, score=score)

    def train_valid_phase(self, tsTrain):
        train, valid = _array(tsTrain.train, "train"), _array(tsTrain.valid, "valid")
        if train.shape[1] != valid.shape[1]:
            raise ValueError("InterFusion train and valid channel counts differ")
        if len(train) < self.window_length or len(valid) < self.window_length:
            raise ValueError("InterFusion requires complete training and validation windows")
        self._channels = train.shape[1]
        report_progress("fit_training_scaler", device="cuda")
        self._scaler = MinMaxScaler().fit(train)
        train = np.clip(self._scaler.transform(train), -3, 3).astype(np.float32)
        valid = np.clip(self._scaler.transform(valid), -3, 3).astype(np.float32)
        utrain = np.zeros((len(train), int(self.params["u_dim"])), np.float32)
        uvalid = np.zeros((len(valid), int(self.params["u_dim"])), np.float32)
        train_x, train_u = _windows(train, utrain, self.window_length)
        valid_x, valid_u = _windows(valid, uvalid, self.window_length)
        report_progress("official_graph_build_started", device="cuda")
        self._make_graph(self._channels)
        report_progress("official_graph_build_finished", device="cuda")
        tf = self._tf.tf
        self._session = tf.Session(graph=self._graph)
        self._session.run(tf.global_variables_initializer())
        pre_epochs, epochs = int(self.params["pretrain_max_epoch"]), int(self.params["max_epoch"])
        for epoch in range(1, pre_epochs + 1):
            batches = _batches(train_x, train_u, self.batch_size)
            report_progress("pretrain", unit="batch", completed=0, total=len(batches), epoch=epoch, epochs=pre_epochs, device="cuda")
            for done, (xb, ub) in enumerate(batches, 1):
                self._session.run([self._tf.pre_op, self._tf.pre_loss], {self._tf.x: xb, self._tf.u: ub, self._tf.lr: self.params["initial_lr"], self._tf.training: True})
                report_progress("pretrain", unit="batch", completed=done, total=len(batches), epoch=epoch, epochs=pre_epochs, device="cuda")
        for epoch in range(1, epochs + 1):
            batches = _batches(train_x, train_u, self.batch_size)
            report_progress("fit", unit="batch", completed=0, total=len(batches), epoch=epoch, epochs=epochs, device="cuda")
            for done, (xb, ub) in enumerate(batches, 1):
                self._session.run([self._tf.op, self._tf.full_loss], {self._tf.x: xb, self._tf.u: ub, self._tf.lr: self.params["initial_lr"], self._tf.training: True})
                report_progress("fit", unit="batch", completed=done, total=len(batches), epoch=epoch, epochs=epochs, device="cuda")
            vbatches = _batches(valid_x, valid_u, self.batch_size)
            report_progress("validate", unit="batch", completed=0, total=len(vbatches), epoch=epoch, epochs=epochs, device="cuda")
            for done, (xb, ub) in enumerate(vbatches, 1):
                self._session.run(self._tf.full_loss, {self._tf.x: xb, self._tf.u: ub, self._tf.training: False})
                report_progress("validate", unit="batch", completed=done, total=len(vbatches), epoch=epoch, epochs=epochs, device="cuda")

    def test_phase(self, tsData):
        if self._session is None:
            raise RuntimeError("InterFusion must be trained before scoring")
        test = _array(tsData.test, "test")
        if test.shape[1] != self._channels:
            raise ValueError("InterFusion train and test channel counts differ")
        if len(test) < self.window_length:
            raise ValueError("InterFusion test data contains no complete window")
        test = np.clip(self._scaler.transform(test), -3, 3).astype(np.float32)
        u = np.zeros((len(test), int(self.params["u_dim"])), np.float32)
        x, u = _windows(test, u, self.window_length)
        batches, parts = _batches(x, u, self.test_batch_size), []
        report_progress("score_windows", unit="batch", completed=0, total=len(batches), device="cuda")
        for done, (xb, ub) in enumerate(batches, 1):
            native = self._session.run(self._tf.score, {self._tf.x: xb, self._tf.u: ub, self._tf.training: False})
            parts.append(np.sum(native[:, -1, :], axis=-1))
            report_progress("score_windows", unit="batch", completed=done, total=len(batches), device="cuda")
        scores = np.concatenate(parts)
        latency = int(self.params["anomaly_score_calculate_latency"])
        if not 1 <= latency <= self.window_length:
            raise ValueError("InterFusion anomaly score latency must be in [1, window_length]")
        if latency > 1:
            scores = np.convolve(scores, np.ones(latency) / latency, mode="valid")
        self._score = -scores.astype(np.float64)
        if not np.isfinite(self._score).all():
            raise ValueError("InterFusion produced nonfinite anomaly scores")

    def anomaly_score(self):
        return self._score
