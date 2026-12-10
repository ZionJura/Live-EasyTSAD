"""Parallel evaluation for adapters that explicitly declare curve independence."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

from ..Methods import BaseMethodMeta


def run_independent_curves(schema, datasets, parameters):
    adapter = BaseMethodMeta.registry.get(schema.method)
    workers = getattr(schema, "curve_workers", 1)
    if workers <= 1 or not getattr(adapter, "curve_independent", False):
        return False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for dataset, curves in datasets.items():
            statistic = Path(schema.pm.get_rt_statistic_path(schema.method, schema.schema, dataset))
            work = [(name, curve, schema.pm.get_score_path(schema.method, schema.schema, dataset, name))
                    for name, curve in curves.items()]

            with TemporaryDirectory(dir=statistic.parent) as temporary:
                def run(item):
                    index, (name, curve, _) = item
                    model = adapter(deepcopy(parameters))
                    stats = Path(temporary) / str(index)
                    model.param_statistic(str(stats))
                    start = perf_counter()
                    schema._run_phase("train", dataset, name, model.train_valid_phase, curve)
                    trained = perf_counter()
                    schema._run_phase("inference", dataset, name, model.test_phase, curve)
                    return model.anomaly_score(), stats, trained - start, perf_counter() - trained

                train_time = test_time = 0
                # Bound buffered scores and publish in the same order as serial execution.
                for offset in range(0, len(work), workers):
                    block = work[offset:offset + workers]
                    for (name, _, path), (score, stats, train, test) in zip(
                            block, pool.map(run, enumerate(block, start=offset))):
                        if stats.is_file():
                            stats.replace(statistic)
                        schema._save_score(path, score, dataset, name)
                        train_time += train
                        test_time += test

            path = schema.pm.get_rt_time_path(schema.method, schema.schema, dataset)
            with open(path, "w") as stream:
                json.dump({"train_and_valid": train_time, "test": test_time}, stream, indent=4)
    return True
