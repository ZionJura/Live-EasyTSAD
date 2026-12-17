"""Run the retained TS2Vec + PAI runner and its official score fusion."""
from pathlib import Path
import importlib.util
import random
import tempfile

import numpy as np
import pandas as pd
import torch


def score(module, probe):
    # The controller snapshots upstream and binds one of its source files.
    bound_path = Path(module.__file__).resolve()
    root = next((p for p in bound_path.parents
                 if (p / 'runners' / 'run_ts2vec_uniform_score.py').is_file()
                 and (p / 'aggregators' / 'build_full_table.py').is_file()), None)
    if root is None:
        raise RuntimeError('Cannot locate retained PAI upstream beside bound source')

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
        return loaded

    runner = load('_pai_official_runner', root / 'runners' / 'run_ts2vec_uniform_score.py')
    aggregator_path = root / 'aggregators' / 'build_full_table.py'
    aggregator = module if bound_path == aggregator_path else load('_pai_official_aggregator', aggregator_path)
    def series(value, name):
        x = np.asarray(value, dtype=np.float64)
        if x.ndim == 2 and x.shape[1] == 1:
            x = x[:, 0]
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError(f'PAI requires finite univariate {name} values')
        return x

    values = series(probe['values'], 'test')
    # The default controller probe omits train; its BaseMethod branch uses values.
    train = series(probe.get('train', probe['values']), 'training')
    seed = int(probe.get('seed', 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    else:
        raise RuntimeError('The official TS2Vec runner requires CUDA; the audit must make CUDA available')
    with tempfile.TemporaryDirectory(prefix='pai_probe_') as directory:
        fid = f'probe_{len(train)}_0_0'
        filename = fid + '.csv'
        pd.DataFrame({'value': np.concatenate((train, values)), 'label': 0}).to_csv(
            Path(directory) / filename, index=False)
        result = runner.run_one(filename, directory, directory)
        if result[0] != 'OK':
            raise RuntimeError(f'Official PAI runner failed: {result}')
        aggregator.UNIFORM_TS2VEC = directory
        scores = aggregator._load_score('TS2Vec_ours', fid)
        if scores is None or len(scores) != len(values):
            raise RuntimeError('Official PAI scores do not align with probe values')
        return scores
