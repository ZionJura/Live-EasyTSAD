"""Bridge for the retained DTAAD main.py; the controller must bind that module."""
import numpy as np
import torch


def score(module, probe):
    if not all(hasattr(module, name) for name in ("DTAAD", "convert_to_windows", "backprop", "args")):
        raise ValueError("DTAAD probe requires the retained upstream main.py module")
    train = np.asarray(probe.get("train", probe["values"]), dtype=np.float64)
    values = np.asarray(probe["values"], dtype=np.float64)
    if train.ndim == 1:
        train = train[:, None]
    if values.ndim == 1:
        values = values[:, None]
    if (train.ndim != 2 or values.ndim != 2 or not len(train) or not len(values)
            or train.shape[1] != values.shape[1] or not np.isfinite(train).all()
            or not np.isfinite(values).all()):
        raise ValueError("probe requires finite nonempty train and values with matching channels")
    module.args.model = "DTAAD"
    module.args.Device = "cpu"
    torch.manual_seed(int(probe.get("seed", 42)))
    model = module.DTAAD(train.shape[1]).double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=model.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 5, 0.9)
    train_data = torch.as_tensor(train, dtype=torch.double)
    test_data = torch.as_tensor(values, dtype=torch.double)
    train_windows = module.convert_to_windows(train_data, model)
    test_windows = module.convert_to_windows(test_data, model)
    model.train()
    for epoch in range(5):
        module.backprop(epoch, model, train_windows, train_data, optimizer, scheduler)
    model.eval()
    with torch.no_grad():
        loss, _ = module.backprop(0, model, test_windows, test_data, optimizer, scheduler, training=False)
    return np.asarray(loss).mean(axis=1)
