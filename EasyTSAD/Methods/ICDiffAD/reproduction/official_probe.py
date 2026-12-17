"""Run the retained upstream diffusion model on deterministic probe arrays.

The bridge mirrors the adapter's generic feature padding, official windowing,
and final-epoch protocol; the diffusion and U-Net remain upstream code.
"""
import random

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def score(module, probe):
    params = dict(probe.get("params", {}))
    train = np.asarray(probe["train"])
    values = np.asarray(probe["values"])
    window = int(params.get("window_size", 1024))
    stride = int(params.get("train_stride", 100))
    batch = int(params.get("batch_size", 64))
    features = train.shape[1]
    scaler = (StandardScaler() if params.get("scaler", "minmax").lower()
              in ("standard", "standardize") else MinMaxScaler())
    scaler.fit(train)
    multiple = 2 ** (len(params.get("channel_mults", [1, 2, 4, 8, 8])) - 1)

    def transform(array):
        array = scaler.transform(array).astype(np.float32)
        padding = (-features) % multiple
        if padding:
            array = np.pad(array, ((0, 0), (0, padding)), mode="edge")
        return np.ascontiguousarray(array)

    train, values = transform(train), transform(values)

    def loader(array, step):
        count = max(0, (len(array) - window) // window + 1)
        if not count:
            return []
        windows = np.stack([array[i * step:i * step + window] for i in range(count)])
        tensor = torch.from_numpy(windows).unsqueeze(1)
        return DataLoader(TensorDataset(tensor), batch_size=batch, shuffle=False,
                          num_workers=int(params.get("num_workers", 8)))

    seed = int(params.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # module is the bound official model.model module.
    package = module.__name__.rsplit(".", 1)[0]
    denoise = OmegaConf.create({
        "_target_": package + ".modules.unet_S4.UNet",
        "in_channel": params.get("in_channel", 1),
        "out_channel": params.get("out_channel", 1),
        "inner_channel": params.get("inner_channel", 32),
        "norm_groups": params.get("norm_groups", 32),
        "channel_mults": params.get("channel_mults", [1, 2, 4, 8, 8]),
        "attn_res": params.get("attn_res", [8]),
        "res_blocks": params.get("res_blocks", 3),
        "dropout": params.get("dropout", 0.0),
        "with_noise_level_emb": params.get("with_noise_level_emb", True),
        "time_size": window,
    })
    schedule = {key: params.get(key, default) for key, default in (
        ("schedule", "SNR"), ("n_timestep", 200), ("tsnr", -10),
        ("MT", 10), ("linear_start", 0.0001), ("linear_end", 0.02),
        ("cosine_s", 0.008))}
    model = module.GaussianDiffusion(
        denoise=denoise, window_size=window, loss_type=params.get("loss_type", "l1"),
        conditional=params.get("conditional", False), schedule_opt=schedule,
        gauss_size=params.get("gauss_size", 35), sigma=params.get("sigma", 35.0)
    ).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params.get("learning_rate", 0.0001)))
    train_loader = loader(train, stride)
    for _ in range(int(params.get("num_epochs", 50))):
        model.train()
        for (data,) in train_loader:
            loss = model(data.cuda())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    result = []
    with torch.no_grad():
        for (data,) in loader(values, window):
            data = data.cuda() + 1e-9
            reconstruction = model.sample(data)
            error = (reconstruction - data).square()[:, 0, :, :features]
            result.append(error.mean(dim=-1).cpu().numpy().reshape(-1))
    return np.concatenate(result) if result else np.empty(0, dtype=np.float32)
