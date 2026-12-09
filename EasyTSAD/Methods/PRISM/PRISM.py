"""EasyTSAD adapter for the upstream CNN/StateGrid PRISM variant."""
import random
import warnings

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from skimage.transform import resize
from torch.utils.data import DataLoader, Dataset, random_split

from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress
from .upstream.src.models.cnn_autoencoder.model import CNNAutoEncoder


class _Images(Dataset):
    def __init__(self, values, starts, window, size):
        self.values, self.starts, self.window, self.size = values, starts, window, size

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        window = self.values[start:start + self.window].astype(np.float32)
        image = resize(window, (self.size, self.size), anti_aliasing=True, preserve_range=True)
        image = np.stack([image, image, image]).astype(np.float32)
        # Match the upstream uint8 PNG and ToTensor round trip.
        image = (image * 255).clip(0, 255).astype(np.uint8)
        return torch.from_numpy(image.copy()).float().div_(255)


def _series(values):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError('PRISM requires a finite numeric (time, features) array')
    return values


class PRISM(BaseMethod):
    def __init__(self, params, cuda=None):
        super().__init__()
        self.params = params
        self.window = int(params.get('window_length', 20))
        self.stride = int(params.get('stride', 1))
        self.size = int(params.get('image_size', 64))
        self.batch_size = int(params.get('batch_size', 64))
        self.epochs = int(params.get('epochs', 100))
        self.seed = int(params.get('random_seed', 42))
        if params.get('model', 'cnn_autoencoder') != 'cnn_autoencoder' or params.get('projection', 'StateGrid(TimEHR)') != 'StateGrid(TimEHR)':
            raise ValueError('PRISM adapter supports cnn_autoencoder with StateGrid(TimEHR)')
        if min(self.window, self.stride, self.size, self.batch_size, self.epochs) < 1 or self.size % 8:
            raise ValueError('PRISM requires positive sizes and an image_size divisible by 8')
        self.device = torch.device('cuda' if torch.cuda.is_available() and cuda is not False else 'cpu')
        self.scaler = None
        self.model = None
        self.scores = None

    def _starts(self, length):
        if length <= self.window:
            raise ValueError('PRISM requires series length greater than window_length')
        return list(range(0, length - self.window, self.stride))

    def train_valid_phase(self, tsTrain):
        values = _series(tsTrain.train)
        starts = self._starts(len(values))
        labels = getattr(tsTrain, 'train_label', None)
        if labels is None:
            warnings.warn('PRISM training labels unavailable; assuming all training windows are normal')
        else:
            labels = np.asarray(labels)
            if labels.ndim != 1 or len(labels) != len(values):
                raise ValueError('PRISM requires one training label per timestamp')
            starts = [i for i in starts if not np.any(labels[i:i + self.window] > 0)]
        # ImageFolder sorts sample filenames lexicographically before random_split.
        starts.sort(key=lambda i: f'sample_{i}.png')
        split = float(self.params.get('val_split', 0.2))
        n_train = int((1 - split) * len(starts))
        if not 0 < n_train < len(starts):
            raise ValueError('PRISM requires nonempty training and validation image splits')
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.scaler = MinMaxScaler()
        report_progress('fit training scaler', device=self.device)
        scaled = self.scaler.fit_transform(values)
        report_progress('fit training scaler complete', device=self.device)
        images = _Images(scaled, starts, self.window, self.size)
        train, valid = random_split(images, [n_train, len(images) - n_train], generator=torch.Generator().manual_seed(self.seed))
        train_loader = DataLoader(train, batch_size=self.batch_size, shuffle=True, num_workers=0)
        valid_loader = DataLoader(valid, batch_size=self.batch_size, shuffle=False, num_workers=0)
        self.model = CNNAutoEncoder().to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.params.get('learning_rate', 0.001)))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=float(self.params.get('scheduler_factor', 0.5)), patience=int(self.params.get('scheduler_patience', 5)))
        loss_fn = torch.nn.MSELoss()
        best_loss, best_state, counter = None, None, 0
        patience = int(self.params.get('patience', 10))
        min_delta = float(self.params.get('min_delta', 0.0001))
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for x in progress_iter(train_loader, 'train autoencoder', unit='batch', total=len(train_loader), device=self.device, epoch=epoch, epochs=self.epochs):
                x = x.to(self.device)
                loss = loss_fn(self.model(x), x)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            self.model.eval()
            losses = []
            with torch.no_grad():
                for x in progress_iter(valid_loader, 'validate autoencoder', unit='batch', total=len(valid_loader), device=self.device, epoch=epoch, epochs=self.epochs):
                    x = x.to(self.device)
                    losses.append(loss_fn(self.model(x), x).item())
            val_loss = sum(losses) / len(losses)
            scheduler.step(val_loss)
            if best_loss is None or val_loss <= best_loss - min_delta:
                best_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)

    def test_phase(self, tsData):
        if self.model is None or self.scaler is None:
            raise RuntimeError('PRISM must be trained before scoring')
        values = _series(tsData.test)
        starts = self._starts(len(values))
        if values.shape[1] != self.scaler.n_features_in_:
            raise ValueError('PRISM train and test feature counts differ')
        scaled = self.scaler.transform(values)
        loader = DataLoader(_Images(scaled, starts, self.window, self.size), batch_size=self.batch_size, shuffle=False, num_workers=0)
        errors = []
        self.model.eval()
        with torch.no_grad():
            for x in progress_iter(loader, 'score autoencoder', unit='batch', total=len(loader), device=self.device):
                x = x.to(self.device)
                errors.extend(((x - self.model(x)) ** 2).mean(dim=(1, 2, 3)).cpu().numpy())
        # Each start owns the following stride positions; extend the last score.
        indices = np.minimum(np.arange(len(values)) // self.stride, len(errors) - 1)
        self.scores = np.asarray(errors, dtype=np.float64)[indices]

    def anomaly_score(self):
        return self.scores
