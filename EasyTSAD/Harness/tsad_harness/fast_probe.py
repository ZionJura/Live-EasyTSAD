"""Bounded method-local, CPU-only execution probe before full evaluation."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import tomllib

from . import runner
from .config import ROOT, load

PROBE_VER = '2'
_MARKER = 'TSAD_FAST_PROBE_RESULT='


def _hash(paths):
    h = hashlib.sha256()
    for path in paths:
        path = Path(path)
        h.update(str(path.name).encode())
        if path.is_file():
            h.update(path.read_bytes())
        else:
            h.update(b'<missing>')
    return h.hexdigest()


def run_fast_probe(task, *, timeout=60, cache_dir=None):
    """Run one probe in the registered environment and cache by its inputs."""
    method_dir = task.method_dir
    env_name = runner.method_env(task.method)
    if not env_name:
        return {'status': 'ENV_FAILURE', 'error': 'Method environment is not registered', 'cached': False}
    spec = runner._registry().get(env_name, {})
    project = ROOT / spec.get('project', f'envs/{env_name}')
    venv = project / ('.venv' if project.resolve() == (method_dir / 'environment').resolve() else 'venv')
    metadata = sorted(venv.glob('lib/python*/site-packages/*.dist-info/METADATA'))
    interface = method_dir / 'reproduction/adapter.yaml'
    key = {'code_hash': runner.source_hash(method_dir),
           'config_hash': _hash([method_dir / 'config.toml', interface]),
           'env_hash': _hash([project / 'pyproject.toml', project / 'uv.lock', venv / 'pyvenv.cfg', *metadata]),
           'probe_ver': PROBE_VER}
    identity = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    cache = Path(cache_dir) if cache_dir is not None else method_dir / 'reproduction/fast-probe-cache'
    result_path = cache / (identity + '.json')
    try:
        saved = json.loads(result_path.read_text())
        if saved.get('key') == key and saved.get('status') in {'PASS', 'ENV_FAILURE', 'MISSING_PARAM', 'CODE_ERROR', 'TIMEOUT'}:
            return {**saved, 'cached': True}
    except (OSError, ValueError, TypeError):
        pass
    env = {**load().network_env(), 'UV_NO_SYNC': '1', 'CUDA_VISIBLE_DEVICES': '',
           'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT / 'EasyTSAD/Harness'), str(method_dir),
                                        str(method_dir / 'upstream'), os.environ.get('PYTHONPATH', '')])
    command = [str(runner.TSAD), 'run', task.method, '--', 'python', '-m',
               'tsad_harness.fast_probe', task.method, str(method_dir)]
    started = time.monotonic()
    try:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            output, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            output, _ = proc.communicate()
            result = {'status': 'TIMEOUT', 'error': f'Probe exceeded {timeout}s', 'output': output[-4000:]}
        else:
            lines = [line[len(_MARKER):] for line in output.splitlines() if line.startswith(_MARKER)]
            try:
                result = json.loads(lines[-1])
            except (IndexError, ValueError):
                result = {'status': 'ENV_FAILURE', 'error': 'Probe process did not return a result', 'output': output[-4000:]}
    except OSError as error:
        result = {'status': 'ENV_FAILURE', 'error': str(error)}
    result.update(key=key, elapsed_s=round(time.monotonic() - started, 3), cached=False)
    cache.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=cache, prefix='.probe-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(result, stream, ensure_ascii=False)
        os.replace(tmp, result_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return result


def _child(method, method_dir):
    import importlib
    import numpy as np
    try:
        from EasyTSAD.DataFactory import TSData, MTSData
        import EasyTSAD.Methods
        methods_dir = str(Path(method_dir).resolve().parent)
        if methods_dir not in EasyTSAD.Methods.__path__:
            EasyTSAD.Methods.__path__.insert(0, methods_dir)
        module = importlib.import_module(f'EasyTSAD.Methods.{method}.{method}')
        cls = getattr(module, method)
    except (ImportError, ModuleNotFoundError) as error:
        return {'status': 'ENV_FAILURE', 'error': repr(error)}
    except Exception as error:
        return {'status': 'CODE_ERROR', 'error': repr(error)}
    try:
        config = tomllib.loads((Path(method_dir) / 'config.toml').read_text())
        params = dict(config['Model_Params']['Default'])
        json.dumps(config, allow_nan=False)
    except KeyError as error:
        return {'status': 'MISSING_PARAM', 'error': repr(error)}
    except (OSError, ValueError, TypeError) as error:
        return {'status': 'CODE_ERROR', 'error': f'Config/manifest serialization: {error}'}
    try:
        for key in params:
            if key.lower() in {'epoch', 'epochs', 'num_epochs', 'n_epochs', 'max_epochs'}:
                params[key] = 1
            elif key.lower() in {'batch_size', 'batchsize'}:
                params[key] = min(8, params[key])
        model = cls(params)
        t = np.arange(256, dtype=float)
        values = np.sin(t / 7) + .3 * np.cos(t / 13) + t / 1000
        labels = np.zeros(len(values), dtype=int)
        interface = Path(method_dir) / 'reproduction/adapter.yaml'
        if interface.is_file():
            import yaml
            compatibility = (yaml.safe_load(interface.read_text()) or {}).get('compatibility') or {}
        else:
            compatibility = {}
        is_mts = compatibility.get('dataset_types') == ['MTS']
        if is_mts:
            values = np.stack([values, np.sin(t / 11) + .2 * np.cos(t / 5)], axis=1)
        data_type = MTSData if is_mts else TSData
        data = data_type(values.copy(), values.copy(), values.copy(), labels.copy(), labels.copy(), labels.copy(), {})
        model.train_valid_phase(data)
        model.test_phase(data)
        score = np.asarray(model.anomaly_score())
        if score.ndim != 1 or not 1 < len(score) <= len(data.test) or not np.isfinite(score).all():
            raise ValueError('Scores must be a nonempty finite 1D suffix of the test series')
        if np.var(score.astype(float)) < 1e-12:
            raise ValueError('Degenerate scores: variance below 1e-12')
        return {'status': 'PASS', 'score_length': len(score), 'test_length': len(data.test),
                'alignment': 'right', 'input_type': 'MTS' if is_mts else 'UTS', 'pid': os.getpid()}
    except KeyError as error:
        return {'status': 'MISSING_PARAM', 'error': repr(error)}
    except (ImportError, ModuleNotFoundError) as error:
        return {'status': 'ENV_FAILURE', 'error': repr(error)}
    except Exception as error:
        return {'status': 'CODE_ERROR', 'error': repr(error)}


if __name__ == '__main__':
    import sys
    print(_MARKER + json.dumps(_child(sys.argv[1], sys.argv[2]), allow_nan=False))
