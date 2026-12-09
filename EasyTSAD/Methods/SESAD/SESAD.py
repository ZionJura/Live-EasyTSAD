"""EasyTSAD adapter for the official SESAD subspace and LSTM method."""
import math

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


class SESAD(BaseMethod):
    def __init__(self, params):
        self.window_size = int(params.get("window_size", 140))
        self.stride = int(params.get("stride", math.ceil(self.window_size / 10)))
        self.neighbor = int(params.get("neighbor", 5))
        self.split_length = int(params.get("split_length", 10))
        self.train_fraction = float(params.get("train_fraction", 0.3))
        self.train_repeat = int(params.get("train_repeat", 3))
        self.batch_size = int(params.get("batch_size", 256))
        self.epochs = int(params.get("epochs", 100))
        self.validation_split = float(params.get("validation_split", 0.1))
        self.learning_rate = float(params.get("learning_rate", 0.003))
        self.alpha = params.get("alpha", "dimension - 1")
        self.shuffle_train = params.get("shuffle_train", True)
        if min(self.window_size - 1, self.stride, self.neighbor, self.split_length, self.train_repeat, self.batch_size, self.epochs) < 1:
            raise ValueError("SESAD window, stride, neighbor, sequence, and training parameters must be positive")
        if not 0 < self.train_fraction <= 1 or not 0 <= self.validation_split < 1:
            raise ValueError("Invalid SESAD training or validation fraction")
        self.scaler = MinMaxScaler()
        self.model = None
        self.__anomaly_score = None
        self.channels = None

    def _input(self, values):
        data = np.asarray(values, dtype=float)
        if data.ndim != 2 or data.shape[1] < 2 or not np.isfinite(data).all():
            raise ValueError("SESAD requires a finite time-by-channel array with at least two channels")
        if self.channels is not None and data.shape[1] != self.channels:
            raise ValueError("SESAD training and test channel counts must match")
        return data

    def _dissimilarity(self, data, phase):
        alpha = data.shape[1] - 1 if self.alpha == "dimension - 1" else int(self.alpha)
        if not 1 <= alpha < data.shape[1]:
            raise ValueError("SESAD alpha must be between 1 and the number of channels minus one")
        starts = range(0, len(data) - self.window_size - 1, self.stride)
        if len(starts) - self.neighbor <= self.split_length + 1:
            raise ValueError("SESAD series is too short for its windows and supervised sequences")
        spaces = []
        for start in progress_iter(starts, phase + " PCA", unit="window"):
            window = data[start:start + self.window_size]
            covariance = np.cov(window - np.mean(window), rowvar=False)
            values, vectors = np.linalg.eig(covariance)
            spaces.append(vectors[:, values.argsort()[:-(alpha + 1):-1]])
        result = []
        for t in progress_iter(range(self.neighbor, len(spaces)), phase + " dissimilarity", unit="window"):
            current = spaces[t]
            eigenvalues = []
            for lag in range(1, self.neighbor + 1):
                previous = spaces[t - lag]
                matrix = current.T @ previous @ previous.T @ current
                eigenvalues.append(min(np.linalg.eigvals(matrix)).real)
            result.append(abs(1 - sum(eigenvalues) / self.neighbor))
        return np.asarray(result, dtype=float)

    def _sequences(self, values):
        length = self.split_length + 1
        # Preserve the upstream range boundary, which omits the last possible sequence.
        sequences = np.asarray([values[i:i + length] for i in range(len(values) - length)])
        if not len(sequences):
            raise ValueError("SESAD series is too short for supervised sequences")
        return sequences

    def train_valid_phase(self, tsTrain):
        from tensorflow import keras

        data = self._input(tsTrain.train)
        self.channels = data.shape[1]
        self.model = None
        self.__anomaly_score = None
        dissimilarity = self._dissimilarity(data, "train")
        scaled = self.scaler.fit_transform(dissimilarity.reshape(-1, 1)).ravel()
        sequences = self._sequences(scaled)
        count = round(self.train_fraction * len(sequences))
        if count < 1:
            raise ValueError("SESAD has no training sequences after the official training split")
        train = np.repeat(sequences[:count], self.train_repeat, axis=0)
        if self.shuffle_train:
            np.random.shuffle(train)
        if self.validation_split and int(len(train) * (1 - self.validation_split)) in (0, len(train)):
            raise ValueError("SESAD has too few training sequences for the validation split")
        x_train = train[:, :-1, None]
        y_train = train[:, -1]
        model = keras.Sequential([
            keras.layers.LSTM(self.split_length, input_shape=(self.split_length, 1), return_sequences=True),
            keras.layers.LSTM(20, return_sequences=False),
            keras.layers.Dense(1),
            keras.layers.Activation("tanh"),
        ])
        model.compile(loss="mae", optimizer=keras.optimizers.RMSprop(learning_rate=self.learning_rate))
        epochs = self.epochs
        train_count = int(len(train) * (1 - self.validation_split)) if self.validation_split else len(train)
        train_batches = math.ceil(train_count / self.batch_size)
        validation_batches = math.ceil((len(train) - train_count) / self.batch_size)

        class FitProgress(keras.callbacks.Callback):
            def on_epoch_begin(self, epoch, logs=None):
                self.current_epoch = epoch + 1
                report_progress("LSTM training", unit="batch", completed=0, total=train_batches, epoch=self.current_epoch, epochs=epochs)

            def on_train_batch_end(self, batch, logs=None):
                report_progress("LSTM training", unit="batch", completed=batch + 1, total=train_batches, epoch=self.current_epoch, epochs=epochs)

            def on_test_begin(self, logs=None):
                report_progress("LSTM validation", unit="batch", completed=0, total=validation_batches, epoch=self.current_epoch, epochs=epochs)

            def on_test_batch_end(self, batch, logs=None):
                report_progress("LSTM validation", unit="batch", completed=batch + 1, total=validation_batches, epoch=self.current_epoch, epochs=epochs)

        model.fit(x_train, y_train, batch_size=self.batch_size, epochs=epochs,
                  validation_split=self.validation_split, callbacks=[FitProgress()], verbose=0)
        self.model = model

    def test_phase(self, tsData):
        from tensorflow import keras

        if self.model is None:
            raise RuntimeError("SESAD must be fitted before scoring")
        data = self._input(tsData.test)
        dissimilarity = self._dissimilarity(data, "test")
        scaled = self.scaler.transform(dissimilarity.reshape(-1, 1)).ravel()
        sequences = self._sequences(scaled)
        x_test = sequences[:, :-1, None]
        # Keras predict defaults to batches of 32, as in the upstream call.
        batches = math.ceil(len(x_test) / 32)

        class PredictProgress(keras.callbacks.Callback):
            def on_predict_begin(self, logs=None):
                report_progress("LSTM prediction", unit="batch", completed=0, total=batches)

            def on_predict_batch_end(self, batch, logs=None):
                report_progress("LSTM prediction", unit="batch", completed=batch + 1, total=batches)

        predictions = self.model.predict(x_test, callbacks=[PredictProgress()], verbose=0).reshape(-1)
        errors = np.abs(sequences[:, -1] - predictions)
        scores = np.zeros(len(data), dtype=float)
        for i in progress_iter(range(len(errors)), "score alignment", unit="window"):
            start = (i + self.split_length) * self.stride
            end = min(start + self.window_size, len(data))
            scores[start:end] = np.maximum(scores[start:end], errors[i])
        if not np.isfinite(scores).all():
            raise ValueError("SESAD produced non-finite anomaly scores")
        self.__anomaly_score = scores

    def anomaly_score(self):
        return self.__anomaly_score
