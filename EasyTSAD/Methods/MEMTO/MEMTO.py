"""EasyTSAD adapter for the official MEMTO model.

Test tails are padded by repeating their final observation; only real positions
are returned. K-means has no iteration callback in the upstream dependency.
"""
import copy
import random

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset, Subset
from kmeans_pytorch import kmeans

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.model.Transformer import TransformerVar
from .upstream.model.loss_functions import EntropyLoss, GatheringLoss


class MEMTO(BaseMethod):
    def __init__(self, params):
        self.params = params
        self.win_size = int(params.get('win_size', 100))
        self.step = int(params.get('step', 100))
        if self.win_size != 100 or self.step != 100:
            raise ValueError('MEMTO requires win_size=step=100 for point alignment')
        self.batch_size = int(params.get('batch_size', 8))
        self.epochs = int(params.get('num_epochs', 10))
        self.n_memory = int(params.get('n_memory', 128))
        self.d_model = int(params.get('d_model', 512))
        self.lambd = float(params.get('lambd', 0.01))
        self.temperature = float(params.get('temperature', 0.1))
        self.val_ratio = float(params.get('val_ratio', 0.2))
        self.patience = int(params.get('patience', 10))
        if self.batch_size < 1 or self.epochs < 1 or self.n_memory < 1 or self.temperature <= 0:
            raise ValueError('MEMTO requires positive batch_size, num_epochs, n_memory and temperature')
        if not 0 < self.val_ratio < 1:
            raise ValueError('val_ratio must be between 0 and 1')
        if not torch.cuda.is_available():
            raise RuntimeError('The upstream MEMTO memory module requires CUDA')
        self.device = torch.device('cuda:0')
        self.scaler = StandardScaler()
        self.model = None
        self.__anomaly_score = None

    @staticmethod
    def _array(values):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or not len(x) or not x.shape[1]:
            raise ValueError('MEMTO expects a nonempty [time, channels] array')
        if not np.isfinite(x).all():
            raise ValueError('MEMTO expects finite numeric input')
        return x

    def _model(self, channels, initial=None):
        return TransformerVar(win_size=self.win_size, enc_in=channels, c_out=channels,
                              e_layers=3, d_model=self.d_model, n_memory=self.n_memory,
                              device=self.device, memory_initial=False,
                              memory_init_embedding=initial,
                              phase_type='second_train' if initial is not None else 'first_train').to(self.device)

    def _fit_phase(self, model, train_loader, valid_loader, phase, lr):
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        entropy = EntropyLoss()
        best_loss = float('inf')
        best_state = best_memory = None
        stale = 0
        for epoch in range(1, self.epochs + 1):
            model.train()
            for (batch,) in progress_iter(train_loader, phase + '_train', unit='batch',
                                           device=self.device, epoch=epoch, epochs=self.epochs):
                x = batch.to(self.device)
                optimizer.zero_grad()
                result = model(x)
                loss = torch.mean((result['out'] - x) ** 2) + self.lambd * entropy(result['attn'])
                loss.backward()
                optimizer.step()
                # Memory is a mutable tensor, not a Parameter in the upstream model.
                model.mem_module.mem = model.mem_module.mem.detach()
            model.eval()
            losses = []
            with torch.no_grad():
                for (batch,) in progress_iter(valid_loader, phase + '_validation', unit='batch',
                                               device=self.device, epoch=epoch, epochs=self.epochs):
                    x = batch.to(self.device)
                    result = model(x)
                    losses.append((torch.mean((result['out'] - x) ** 2) +
                                   self.lambd * entropy(result['attn'])).item())
            val_loss = float(np.mean(losses))
            if not np.isfinite(val_loss):
                raise ValueError('MEMTO validation loss is not finite')
            if val_loss <= best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                best_memory = model.mem_module.mem.detach().clone()
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        model.load_state_dict(best_state)
        model.mem_module.mem = best_memory
        return model

    def train_valid_phase(self, tsTrain):
        x = self._array(tsTrain.train)
        self.channels = x.shape[1]
        report_progress('fit_standard_scaler', device=self.device)
        x = self.scaler.fit_transform(x).astype(np.float32)
        n = len(x) // self.win_size
        train_use = int(n * (1 - self.val_ratio))
        val_use = int(n * self.val_ratio)
        k_use = int(train_use * 0.1)
        min_k_windows = (self.n_memory + self.win_size - 1) // self.win_size
        if train_use < 1 or val_use < 1 or n - val_use < min_k_windows:
            # Reserve the final full window for validation. Distinct, possibly
            # overlapping windows come entirely from the preceding observations.
            train_end = len(x) - self.win_size
            available = max(0, train_end - self.win_size + 1)
            if available < min_k_windows:
                raise ValueError('MEMTO cannot initialize memory: training_points={}, '
                                 'validation_points={}, available_training_windows={}, '
                                 'required_kmeans_windows={}, memory_centers={}'.format(
                                     len(x), self.win_size, available, min_k_windows, self.n_memory))
            starts = list(range(min_k_windows))
            short_windows = [x[i:i + self.win_size] for i in starts]
            short_windows.append(x[train_end:])
            dataset = TensorDataset(torch.from_numpy(np.stack(short_windows)))
            train_ids = list(range(min_k_windows))
            valid_ids = [min_k_windows]
            k_ids = train_ids
        else:
            windows = torch.from_numpy(x[:n * self.win_size].reshape(n, self.win_size, self.channels))
            dataset = TensorDataset(windows)
            start = random.randrange(train_use)
            train_ids = list(range(start)) + list(range(start + val_use, n))
            valid_ids = list(range(start, start + val_use))
            # The upstream 10% subset can be too small for short series. In that
            # case use the minimum number of held-in training windows required.
            k_ids = train_ids[:min_k_windows] if k_use < min_k_windows else list(range(k_use))
        def loader(indices):
            return DataLoader(Subset(dataset, indices), batch_size=self.batch_size, shuffle=True)
        train_loader, valid_loader, k_loader = loader(train_ids), loader(valid_ids), loader(k_ids)
        model = self._model(self.channels)
        model = self._fit_phase(model, train_loader, valid_loader, 'first', float(self.params.get('lr', 0.0)))
        model.eval()
        queries = []
        with torch.no_grad():
            for (batch,) in progress_iter(k_loader, 'memory_queries', unit='batch', device=self.device):
                queries.append(model(batch.to(self.device))['queries'].detach())
        points = torch.cat(queries, dim=0).reshape(-1, self.d_model)
        report_progress('kmeans_start', device=self.device)
        _, centers = kmeans(X=points, num_clusters=self.n_memory, distance='euclidean', device=self.device)
        report_progress('kmeans_complete', device=self.device)
        model = self._model(self.channels, centers.detach().to(self.device))
        model = self._fit_phase(model, train_loader, valid_loader, 'second', float(self.params.get('second_lr', 0.0)))
        model.mem_module.phase_type = 'test'
        model.eval()
        self.model = model
        self.__anomaly_score = None

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('MEMTO must be trained before scoring')
        x = self._array(tsData.test)
        if x.shape[1] != self.channels:
            raise ValueError('MEMTO test channel count differs from training')
        x = self.scaler.transform(x).astype(np.float32)
        length = len(x)
        remainder = length % self.win_size
        if remainder:
            x = np.concatenate((x, np.repeat(x[-1:], self.win_size - remainder, axis=0)), axis=0)
        windows = torch.from_numpy(x.reshape(-1, self.win_size, self.channels))
        loader = DataLoader(TensorDataset(windows), batch_size=self.batch_size, shuffle=False)
        gathering = GatheringLoss(reduce=False)
        scores = []
        self.model.eval()
        with torch.no_grad():
            for (batch,) in progress_iter(loader, 'score', unit='batch', device=self.device):
                batch = batch.to(self.device)
                result = self.model(batch)
                reconstruction = torch.mean((result['out'] - batch) ** 2, dim=-1)
                latent = torch.softmax(gathering(result['queries'], result['mem']) / self.temperature, dim=-1)
                scores.append((reconstruction * latent).cpu().numpy())
        self.__anomaly_score = np.concatenate(scores, axis=0).reshape(-1)[:length]

    def anomaly_score(self):
        return self.__anomaly_score
