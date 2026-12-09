import copy
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.model import PatchChannelEncoder, PatchEncoder
from .upstream.utils.data_preprocess import preprocess_to_patches, _tsdataset
from .upstream.utils.evaluation import (fit_mahalanobis, calculate_anomaly_scores_mahalanobis,
    collect_ordered_embeddings, build_velocity_bank, calculate_anomaly_scores_velocity,
    calculate_anomaly_scores, distribute_patch_scores_to_points)
from .upstream.utils.utils import create_memory_bank


class _ProgressLoader:
    def __init__(self, loader, step, device):
        self.loader, self.step, self.device = loader, step, device

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return iter(progress_iter(self.loader, self.step, unit='batch', total=len(self.loader), device=self.device))


def _train(model, loader, patches, device, num_iters, lr, step, fraction):
    """Upstream train_model, with completed-iteration reporting and scalar-index repair."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    window = num_iters * fraction
    iteration, best_loss = 0, float('inf')
    best = copy.deepcopy(model.state_dict())
    model.train()
    report_progress('training', unit='iteration', completed=0, total=num_iters, device=device)
    while iteration < num_iters:
        for batch, indices in loader:
            if iteration >= num_iters:
                break
            iteration += 1
            current_lr = lr / 10 + (lr - lr / 10) * 0.5 * (1 + math.cos(math.pi * iteration / num_iters))
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            batch = batch.to(device, non_blocking=True)
            indices = indices.reshape(-1)
            size = batch.shape[0]
            weight = 1.0 - iteration / window if iteration < window else 0.0
            if weight > 0:
                prev, nxt = indices - step, indices + step
                prev_ok = (prev >= 0) & (prev < len(patches))
                next_ok = (nxt >= 0) & (nxt < len(patches))
                prev, nxt = prev.clamp(0, len(patches)-1), nxt.clamp(0, len(patches)-1)
                zeros = torch.zeros_like(patches[0])
                prev_patches = torch.stack([patches[prev[i]] if prev_ok[i] else zeros for i in range(size)]).to(device, non_blocking=True)
                next_patches = torch.stack([patches[nxt[i]] if next_ok[i] else zeros for i in range(size)]).to(device, non_blocking=True)
                embeddings = model.embedding(torch.cat([batch, prev_patches, next_patches], dim=0))
                anchor, before, after = embeddings[:size], embeddings[size:2*size], embeddings[2*size:]
                valid = prev_ok.to(device) & next_ok.to(device)
                if valid.any():
                    back = F.normalize(anchor[valid] - before[valid], dim=1, eps=1e-12)
                    forward = F.normalize(after[valid] - anchor[valid], dim=1, eps=1e-12)
                    smooth = (1.0 - (back * forward).sum(dim=1)).mean()
                else:
                    smooth = torch.tensor(0.0, device=device)
                loss = weight * smooth
            else:
                with torch.no_grad():
                    model.embedding(batch)
                loss = torch.tensor(0.0, device=device, requires_grad=True)
            optimizer.zero_grad(set_to_none=True)
            # Upstream has no differentiable loss when no valid triples exist.
            if loss.requires_grad:
                loss.backward()
            optimizer.step()
            if loss.item() < best_loss:
                best_loss = loss.item()
                best = copy.deepcopy(model.state_dict())
            report_progress('training', unit='iteration', completed=iteration, total=num_iters, device=device)
    model.load_state_dict(best)


class VACE(BaseMethod):
    def __init__(self, params):
        self.params = params
        self.patch_size = int(params.get('patch_size', 96))
        self.stride = int(params.get('stride', 1))
        self.batch_size = int(params.get('batch_size', 512))
        self.num_iters = int(params.get('num_iters', 20))
        self.lr = float(params.get('lr', 1e-4))
        self.seed = int(params.get('seed', 2027))
        self.use_revin = params.get('use_revin', True)
        self.encoder = params.get('encoder', 'PatchChannelEncoder')
        self.channel_expansion = int(params.get('channel_expansion', 8))
        self.use_bn = params.get('use_bn', True)
        self.pretext_fraction = float(params.get('pretext_fraction', 1.0))
        self.use_mahalanobis = params.get('use_mahalanobis', True)
        self.velocity_weight = float(params.get('velocity_weight', 1.0))
        self.velocity_delta = int(params.get('velocity_delta', 48))
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scores = None
        if self.patch_size < 1 or self.stride != 1 or self.batch_size < 1 or self.num_iters < 1 or self.velocity_delta < 1 or self.pretext_fraction < 0:
            raise ValueError('VACE requires positive patch size, batch size, iterations and velocity delta, nonnegative pretext fraction, and stride 1')
        if self.encoder not in ('PatchChannelEncoder', 'PatchEncoder'):
            raise ValueError(f'Unknown VACE encoder: {self.encoder}')

    def _data(self, values):
        data = np.asarray(values, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or data.shape[1] == 0:
            raise ValueError('VACE expects a time-by-channel numeric array')
        if len(data) < self.patch_size:
            raise ValueError(f'VACE requires at least {self.patch_size} time points; got {len(data)}')
        return data

    def _loader(self, patches, shuffle):
        return DataLoader(_tsdataset(patches.numpy(), indices=np.arange(len(patches))),
                          batch_size=self.batch_size, shuffle=shuffle)

    def train_valid_phase(self, tsTrain):
        self.scores = None
        data = self._data(tsTrain.train)
        self.channels = data.shape[1]
        count = len(data) - self.patch_size + 1
        if self.velocity_weight != 0:
            n = count - self.velocity_delta
            if n < 2 or min(round(0.1*n), 500, n-1) < 1:
                raise ValueError('VACE needs more training patches to build the velocity bank')
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        if not self.use_revin:
            self.mean = data.mean(axis=0, keepdims=True).astype(np.float32)
            self.std = data.std(axis=0, keepdims=True).astype(np.float32)
            self.std = np.where(self.std == 0, 1e-8, self.std)
            data = (data - self.mean) / self.std
        patches = preprocess_to_patches(data, self.patch_size, 1)
        loader = self._loader(patches, True)
        cls = PatchChannelEncoder if self.encoder == 'PatchChannelEncoder' else PatchEncoder
        kwargs = {'channel_expansion': self.channel_expansion, 'use_bn': self.use_bn} if self.encoder == 'PatchChannelEncoder' else {}
        self.model = cls(in_channels=self.channels, use_revin=self.use_revin, **kwargs).to(self.device)
        _train(self.model, loader, patches, self.device, self.num_iters, self.lr, self.patch_size, self.pretext_fraction)
        if self.use_mahalanobis:
            report_progress('fit_mahalanobis', device=self.device)
            self.mahal = fit_mahalanobis(self.model, _ProgressLoader(loader, 'fit_mahalanobis embeddings', self.device), self.device, reg=1e-6, mode='full')
            report_progress('fit_mahalanobis complete', device=self.device)
        else:
            report_progress('fit positional memory bank', device=self.device)
            self.memory, _ = create_memory_bank(self.model, _ProgressLoader(loader, 'positional bank embeddings', self.device), self.device, num_cores=0.1)
            report_progress('fit positional memory bank complete', device=self.device)
        if self.velocity_weight != 0:
            embeddings = collect_ordered_embeddings(self.model, _ProgressLoader(loader, 'velocity bank embeddings', self.device), self.device)
            report_progress('fit velocity bank clustering', device=self.device)
            self.velocity_bank = build_velocity_bank(embeddings, delta=self.velocity_delta, num_cores=0.1)
            report_progress('fit velocity bank clustering complete', device=self.device)

    def test_phase(self, tsData):
        if not hasattr(self, 'model'):
            raise RuntimeError('VACE must be trained before scoring')
        data = self._data(tsData.test)
        if data.shape[1] != self.channels:
            raise ValueError('VACE training and test channel counts differ')
        if self.velocity_weight != 0 and len(data) - self.patch_size + 1 <= self.velocity_delta:
            raise ValueError('VACE needs more test patches than velocity_delta')
        if not self.use_revin:
            data = (data - self.mean) / self.std
        patches = preprocess_to_patches(data, self.patch_size, 1)
        loader = self._loader(patches, False)
        wrapped = _ProgressLoader(loader, 'positional scoring batches', self.device)
        report_progress('positional scoring', device=self.device)
        if self.use_mahalanobis:
            scores = calculate_anomaly_scores_mahalanobis(self.model, wrapped, self.mahal, self.device)
        else:
            scores = calculate_anomaly_scores(self.model, wrapped, self.memory, self.device, top_k=3)
        report_progress('positional scoring complete', device=self.device)
        if self.velocity_weight != 0:
            report_progress('velocity scoring', device=self.device)
            vel = calculate_anomaly_scores_velocity(self.model, _ProgressLoader(loader, 'velocity scoring embeddings', self.device), self.velocity_bank, self.device, delta=self.velocity_delta, top_k=3)
            report_progress('velocity scoring complete', device=self.device)
            def minmax(values):
                a = np.asarray(values, dtype=np.float32)
                lo, hi = a.min(), a.max()
                return a if hi == lo else (a - lo) / (hi - lo)
            scores = minmax(scores) * (1.0 + self.velocity_weight * minmax(vel))
        report_progress('distribute patch scores', device=self.device)
        self.scores = distribute_patch_scores_to_points(scores, self.patch_size, len(data)).astype(np.float32)
        report_progress('distribute patch scores complete', device=self.device)

    def anomaly_score(self):
        return self.scores
