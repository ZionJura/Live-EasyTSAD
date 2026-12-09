"""EasyTSAD wrapper around the official PaAno patch encoder and scoring code."""
import copy
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .. import BaseMethod
from ...Runtime.Progress import report_progress
from .upstream.model import PatchEncoder
from .upstream.utils.data_preprocess import preprocess_to_patches
from .upstream.utils.utils import create_memory_bank
from .upstream.utils.evaluation import calculate_anomaly_scores, distribute_patch_scores_to_points


def _series(values):
    x = np.asarray(values, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError('PaAno requires a finite (time,) or (time, channels) array')
    return x


def _loader(patches, batch_size, shuffle=False, drop_last=False):
    indexes = torch.arange(len(patches), dtype=torch.long).unsqueeze(1)
    return DataLoader(TensorDataset(patches, indexes), batch_size=batch_size,
                      shuffle=shuffle, drop_last=drop_last)


def _train(model, loader, patches, device, iterations, patch_size, lr):
    """Official train_model, without its global checkpoint file side effect."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device), reduction='none')
    offsets = torch.tensor([-2, -1, 1, 2], dtype=torch.long)
    best_loss = float('inf')
    best_weights = copy.deepcopy(model.state_dict())
    step = 0
    model.train()
    while step < iterations:
        for batch, indices in loader:
            if step >= iterations:
                break
            step += 1
            rate = lr / 10 + (lr - lr / 10) * 0.5 * (1 + math.cos(math.pi * step / iterations))
            for group in optimizer.param_groups:
                group['lr'] = rate
            batch = batch.to(device, non_blocking=True)
            indices = indices.view(-1)
            n = len(batch)
            candidates = indices[:, None] + offsets[None, :]
            valid = (candidates >= 0) & (candidates < len(patches))
            noise = torch.rand_like(candidates.float())
            choice = torch.where(valid, noise, torch.full_like(noise, -1)).argmax(dim=1)
            positive_indices = candidates.gather(1, choice[:, None]).squeeze(1)
            positive_indices[~valid.any(dim=1)] = indices[~valid.any(dim=1)]
            positive = torch.stack([patches[i] for i in positive_indices.tolist()]).to(device, non_blocking=True)
            weight = max(0.0, 1 - step / (iterations / 5))
            if weight > 0:
                target = indices - patch_size
                mask = (target >= 0) & (target < len(patches))
                previous = torch.stack([patches[i] if ok else torch.zeros_like(patches[0])
                                        for i, ok in zip(target.clamp(0, len(patches)-1).tolist(), mask.tolist())]).to(device)
                embedded = model.embedding(torch.cat([batch, positive, previous]))
                anchors, positives, preceding = embedded[:n], embedded[n:2*n], embedded[2*n:]
            else:
                embedded = model.embedding(torch.cat([batch, positive]))
                anchors, positives = embedded[:n], embedded[n:]
            za = F.normalize(model.projection(anchors), dim=1)
            zp = F.normalize(model.projection(positives), dim=1)
            similarities = za @ zp.T
            pos_dist = 1 - similarities.diag()
            masked = similarities.clone()
            masked.diagonal().fill_(float('inf'))
            negative_dist = (1 - masked).max(dim=1).values
            triplet = F.relu(pos_dist - negative_dist + 0.1).mean() / 10
            pretext = torch.tensor(0.0, device=device)
            if weight > 0:
                mask = mask.to(device)
                positive_pairs = torch.cat([anchors[mask], preceding[mask]], dim=1)
                anchor_indices = torch.arange(n, device=device).repeat_interleave(5)
                random_offsets = torch.randint(1, n, (n * 5,), device=device)
                negative_pairs = torch.cat([anchors.repeat_interleave(5, dim=0),
                                            anchors[(anchor_indices + random_offsets) % n]], dim=1)
                features = torch.cat([positive_pairs, negative_pairs])
                labels = torch.cat([torch.ones(len(positive_pairs), device=device),
                                    torch.zeros(len(negative_pairs), device=device)])
                losses = criterion(model.classification_head(features).squeeze(1), labels)
                # No preceding patch can exist for a short sequence or batch.
                pos_loss = losses[:len(positive_pairs)].mean() if len(positive_pairs) else losses.new_zeros(())
                pretext = pos_loss + losses[len(positive_pairs):].mean()
            loss = triplet + weight * pretext
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            report_progress("fit", unit="iteration", completed=step, total=iterations)
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)


class PaAno(BaseMethod):
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.patch_size = int(params.get('patch_size', 96))
        self.batch_size = int(params.get('batch_size', 512))
        self.iterations = int(params.get('num_iters', 100))
        self.lr = float(params.get('lr', 0.0001))
        self.seed = int(params.get('seed', 2027))
        self.use_revin = bool(params.get('use_revin', True))
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scores = None
        if self.patch_size < 1 or self.batch_size < 2 or self.iterations < 1:
            raise ValueError('PaAno requires patch_size >= 1, batch_size >= 2 and num_iters >= 1')
        if int(params.get('stride', 1)) != 1:
            raise ValueError('PaAno point scoring requires stride 1')

    def train_valid_phase(self, tsTrain):
        train = _series(tsTrain.train)
        if len(train) < self.patch_size + 3:
            raise ValueError('PaAno requires at least patch_size + 3 training points for its top-3 memory bank')
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.mean = train.mean(axis=0, keepdims=True)
        self.std = train.std(axis=0, keepdims=True)
        self.std = np.where(self.std == 0, 1e-8, self.std)
        self.channels = train.shape[1]
        if not self.use_revin:
            train = (train - self.mean) / self.std
        patches = preprocess_to_patches(train, self.patch_size, 1)
        # A singleton batch cannot form the upstream random negative pairs.
        drop_last = len(patches) % self.batch_size == 1
        loader = _loader(patches, self.batch_size, shuffle=True, drop_last=drop_last)
        self.model = PatchEncoder(in_channels=self.channels, use_revin=self.use_revin,
                                  layers=self.params.get('layers', [128, 256, 128, 64]),
                                  kss=self.params.get('kss', [7, 5, 3, 3]),
                                  projection_dim=int(self.params.get('projection_dim', 256)),
                                  revin_affine=bool(self.params.get('revin_affine', False)),
                                  revin_eps=float(self.params.get('revin_eps', 1e-5)),
                                  revin_min_sigma=float(self.params.get('revin_min_sigma', 1e-5))).to(self.device)
        report_progress("prepare_windows")
        _train(self.model, loader, patches, self.device, self.iterations, self.patch_size, self.lr)
        report_progress("build_memory_bank")
        memory_loader = _loader(patches, self.batch_size, shuffle=True)
        self.memory, _ = create_memory_bank(self.model, memory_loader, self.device,
                                           num_cores=float(self.params.get('memory_fraction', 0.1)))

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('PaAno must be trained before scoring')
        train, test = _series(tsData.train), _series(tsData.test)
        if train.shape[1] != self.channels or test.shape[1] != self.channels:
            raise ValueError('PaAno train and test channel counts must match the fitted model')
        if len(test) == 0:
            self.scores = np.empty(0, dtype=np.float32)
            return
        context = np.concatenate([train, test], axis=0)
        if len(context) < self.patch_size:
            raise ValueError('PaAno scoring context must be at least patch_size points')
        if not self.use_revin:
            context = (context - self.mean) / self.std
        patches = preprocess_to_patches(context, self.patch_size, 1)
        scores = calculate_anomaly_scores(self.model, _loader(patches, self.batch_size), self.memory,
                                          self.device, top_k=int(self.params.get('top_k', 3)))
        report_progress("score_windows")
        points = distribute_patch_scores_to_points(scores, self.patch_size, len(context))
        self.scores = points[len(train):]

    def anomaly_score(self):
        return self.scores
