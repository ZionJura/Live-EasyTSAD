"""EasyTSAD adapter for the upstream DeepAnT hierarchical federated preset.

Each all-in-one input entry is one real client. Fog shards are randomly assigned
once; each round samples edges without replacement and performs weighted FedAvg
at both levels. The adapter selects the global round by held-out forecast loss.
"""
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress


def _model_class():
    # Load the official model without its ambiguous top-level `utils` import.
    from .upstream.utils.eval import collect_metrics
    path = Path(__file__).parent / 'upstream' / 'models' / 'deepant.py'
    source = path.read_text(encoding='utf-8').replace('from utils.eval import collect_metrics', '')
    namespace = {'__name__': __name__ + '._deepant', 'collect_metrics': collect_metrics}
    exec(compile(source, str(path), 'exec'), namespace)
    return namespace['DeepAnT']


def _array(data):
    result = np.asarray(data, dtype=np.float32)
    if result.ndim == 1:
        result = result[:, None]
    if result.ndim != 2 or result.shape[1] == 0 or not np.isfinite(result).all():
        raise ValueError('DeepAnT requires finite [time] or [time, channels] numeric data')
    return result


def _identity(values):
    values = np.ascontiguousarray(values)
    return (values.shape, hashlib.sha256(values.tobytes()).digest())


class _Windows(Dataset):
    def __init__(self, values, size, stride):
        self.values = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
        self.size = size
        self.starts = range(0, max(0, len(values) - size + 1), stride)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start = self.starts[idx]
        return self.values[start:start + self.size]


def _average(states, counts):
    total = sum(counts)
    return {key: sum(state[key] * (count / total) for state, count in zip(states, counts))
            for key in states[0]}


class Federated_Learning_for_Multivariate_Time_Series_Anomaly_(BaseMethod):
    def __init__(self, params):
        self.params = dict(params)
        p = self.params
        if p.get('model', 'DeepAnT') != 'DeepAnT' or p.get('paradigm', 'H-FL') != 'H-FL':
            raise ValueError('This adapter implements only the DeepAnT H-FL preset')
        self.window = int(p.get('win_size', 50))
        self.horizon = int(p.get('pred_horizon', 1))
        self.stride = int(p.get('win_stride', 15))
        self.batch_size = int(p.get('batch_size', 1024))
        self.rounds = int(p.get('num_server_rounds', 100))
        self.epochs = int(p.get('local_epochs', 3))
        self.fogs = int(p.get('num_fog_servers', 2))
        self.edges = int(p.get('num_edge_nodes', 3))
        self.nodes = int(p.get('total_nodes', 10))
        self.pull = int(p.get('pull_dim', 2))
        if min(self.window, self.horizon, self.stride, self.batch_size, self.rounds,
               self.epochs, self.edges, self.nodes, self.pull) < 1 or self.fogs < 2:
            raise ValueError('H-FL parameters must be positive and require at least two fog servers')
        if self.nodes // self.fogs < self.edges:
            raise ValueError('H-FL requires at least num_edge_nodes clients in every fog shard')
        if self.window - self.horizon < self.pull ** 2 or self.pull != 2:
            raise ValueError('DeepAnT requires pull_dim=2 and sufficient forecast context')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scores = None

    def train_valid_phase(self, tsTrain):
        raise ValueError(f'DeepAnT H-FL requires {self.nodes} distinct client series in all_in_one; this schema supplies one series')

    def train_valid_phase_all_in_one(self, tsTrains):
        self.model = None
        self.scores = None
        if len(tsTrains) != self.nodes:
            raise ValueError(f'DeepAnT H-FL requires exactly {self.nodes} real client series; all_in_one supplied {len(tsTrains)}')
        clients, identities = [], {}
        channels = None
        for key, data in progress_iter(list(tsTrains.items()), 'prepare_clients', unit='client', total=len(tsTrains)):
            original = _array(data.train)
            identity = _identity(original)
            if identity in identities:
                raise ValueError(f'Clients {identities[identity]!r} and {key!r} have identical training series; client identity is ambiguous')
            identities[identity] = key
            if channels is None:
                channels = original.shape[1]
            if original.shape[1] != channels:
                raise ValueError('H-FL clients must have the same feature count and feature ordering')
            valid = _array(data.valid)
            if valid.shape[1] != channels:
                raise ValueError(f'Client {key!r} validation feature count differs from training')
            if np.shares_memory(np.asarray(data.train), np.asarray(data.valid)) or np.array_equal(original, valid):
                split = int(len(original) * 0.8)
                train, valid = original[:split], original[split:]
            else:
                train = original
            if len(train) < self.window or len(valid) < self.window:
                raise ValueError(f'Client {key!r} needs at least {self.window} training and held-out validation points')
            report_progress('fit_client_scaler', device='cpu')
            scaler = MinMaxScaler().fit(train)
            train_windows = _Windows(scaler.transform(train), self.window, self.stride)
            valid_windows = _Windows(scaler.transform(valid), self.window, self.stride)
            clients.append((identity, scaler, train_windows, valid_windows))
        self.channels = channels
        self.scalers = {identity: scaler for identity, scaler, _, _ in clients}
        model = _model_class()(seq_dim=self.window, feat_dim=channels,
                               kernel_dim_1=int(self.params.get('kernel_dim_1', 11)),
                               kernel_dim_2=int(self.params.get('kernel_dim_2', 7)),
                               pull_dim=self.pull, optimizer=self.params.get('optimizer', 'SGD'),
                               pred_horizon=self.horizon, lr=float(self.params.get('lr', 0.0001))).to(self.device)
        rng = np.random.default_rng(self.params.get('seed'))
        shards = np.array_split(rng.permutation(len(clients)), self.fogs)
        best_loss, best_state = float('inf'), None
        global_state = copy.deepcopy(model.state_dict())
        for round_idx in range(1, self.rounds + 1):
            fog_states, fog_counts = [], []
            for fog_idx, shard in enumerate(shards):
                edge_states, edge_counts = [], []
                chosen = rng.choice(shard, self.edges, replace=False)
                for client_idx in chosen:
                    _, _, train_windows, _ = clients[int(client_idx)]
                    model.load_state_dict(global_state)
                    model.train()
                    optimizer = model.configure_optimizers()
                    loader = DataLoader(train_windows, batch_size=self.batch_size, shuffle=False)
                    for local_epoch in range(1, self.epochs + 1):
                        step = f'round_{round_idx}_fog_{fog_idx + 1}_client_{int(client_idx) + 1}_fit'
                        for batch in progress_iter(loader, step, unit='batch', total=len(loader),
                                                   epoch=local_epoch, epochs=self.epochs, device=self.device):
                            optimizer.zero_grad()
                            loss, _ = model._get_loss(batch.to(self.device))
                            loss.backward()
                            optimizer.step()
                    edge_states.append(copy.deepcopy(model.state_dict()))
                    edge_counts.append(len(train_windows))
                fog_states.append(_average(edge_states, edge_counts))
                fog_counts.append(sum(edge_counts))
            global_state = _average(fog_states, fog_counts)
            model.load_state_dict(global_state)
            model.eval()
            loss_sum, count = 0.0, 0
            with torch.no_grad():
                for client_idx, (_, _, _, windows) in enumerate(clients):
                    loader = DataLoader(windows, batch_size=self.batch_size, shuffle=False)
                    for batch in progress_iter(loader, f'round_{round_idx}_client_{client_idx + 1}_validation',
                                               unit='batch', total=len(loader), device=self.device):
                        loss, _ = model._get_loss(batch.to(self.device))
                        loss_sum += loss.item() * len(batch)
                        count += len(batch)
            if loss_sum / count < best_loss:
                best_loss, best_state = loss_sum / count, copy.deepcopy(global_state)
            report_progress('federated_rounds', unit='round', completed=round_idx, total=self.rounds, device=self.device)
        model.load_state_dict(best_state)
        self.model = model

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('DeepAnT H-FL must be trained before scoring')
        identity = _identity(_array(tsData.train))
        if identity not in self.scalers:
            raise ValueError('Scoring requires a known training client; no scaler is available for this series')
        values = _array(tsData.test)
        if values.shape[1] != self.channels:
            raise ValueError('Test feature count differs from H-FL training')
        if not len(values):
            self.scores = np.empty(0, dtype=np.float32)
            return
        scaled = self.scalers[identity].transform(values).astype(np.float32)
        padded = np.concatenate((np.repeat(scaled[:1], self.window - 1, axis=0), scaled))
        loader = DataLoader(_Windows(padded, self.window, 1), batch_size=self.batch_size, shuffle=False)
        self.model.eval()
        scores = []
        with torch.no_grad():
            for batch in progress_iter(loader, 'score', unit='batch', total=len(loader), device=self.device):
                batch = batch.to(self.device)
                prediction = self.model(batch[:, :-self.horizon, :])
                target = batch[:, -self.horizon:, :].reshape(len(batch), -1)
                scores.append((prediction - target).square().mean(dim=1).cpu().numpy())
        self.scores = np.concatenate(scores)
        if len(self.scores) != len(values) or not np.isfinite(self.scores).all():
            raise ValueError('DeepAnT produced invalid or misaligned anomaly scores')

    def anomaly_score(self):
        return self.scores
