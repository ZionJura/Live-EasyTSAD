#!/usr/bin/env python3
"""Experimental per-method probe for the EasyTSAD leaderboard.

The probe writes only to its artifact directory. It never uses the canonical
``Results`` tree and it never changes formal Verify fields.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "leaderboard/public/benchmark.json"
METHODS_ROOT = ROOT / "EasyTSAD/Methods"
DEFAULT_TIMEOUT = 60
SEED = 2026
SUBSCORES = ("entry_subscore", "runtime_subscore", "output_subscore", "easytsad_subscore")
GRAPH_OR_GLOBAL = {"AutoTSAD", "AxonAD", "CGAD", "CST_GL", "DyEdgeGAT", "GTA", "IDK_TS",
                   "MTAD_GAT", "MTGFLOW", "STGAT_MAD", "PAI", "ZMS", "StatThreshold"}
DIRECT = {"Diff", "MatrixProfile", "SAND"}
EXTERNAL = {"OFA": "GPT-2 model_path and model_revision in config.toml (GPT4TS.py calls from_pretrained)",
            "VANAD": "MAE checkpoint required by VANAD.py::_checkpoint"}
WINDOW_ALIASES = {"Adversarial_HMM_augmentation": "w", "IDK_TS": "width", "Torsk": "pred_length"}
TORCH2_PYTHON = ROOT / "envs/torch2/venv/bin/python"
WORKER_LOCAL = threading.local()
# Paper settings use adapter parameter names. Unspecified settings still come
# from the EasyTSAD method config and its dataset section.
PAPER_SETTINGS = {
    ("ALoRa_T", "MSL"): (1173, {"win_size": 20, "e_layers": 3, "n_heads": 8,
                                "lr": 0.0001, "lambda_reg": 10.0}, {}),
    ("CANDI", "*"): (1393, {"window_size": 10, "batch_size": 256, "train_ratio": 0.8}, {}),
    ("CGAD", "*"): (755, {"seq_in_len": 15, "batch_size": 32, "learning_rate": 0.001,
                          "epochs": 10}, {}),
    ("DTAAD", "*"): (2288, {"window_size": 10, "loss_lambda": 0.8, "weight_decay": 0.00001,
                            "scheduler_step_size": 5, "scheduler_gamma": 0.9}, {}),
    ("MTAD_GAT", "MSL"): (345, {"lookback": 100, "gamma": 0.8, "epochs": 100, "init_lr": 0.001,
                                "gru_hid_dim": 300, "fc_hid_dim": 300, "recon_hid_dim": 300}, {}),
    ("MTGFLOW", "*"): (438, {"window_size": 60, "stride_size": 10, "lr": 0.002}, {}),
    ("PRISM", "*"): (245, {"window_length": 20, "stride": 1}, {}),
    ("USAD", "MSL"): (927, {"window_size": 5, "epochs": 250}, {"median_downsample": 5}),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def method_source(method: str) -> Path | None:
    candidate = METHODS_ROOT / method / (method + ".py")
    if candidate.is_file():
        return candidate
    files = sorted((METHODS_ROOT / method).glob("*.py")) if (METHODS_ROOT / method).is_dir() else []
    return files[0] if files else None


def curve_order(dataset_type: str, dataset: str, manifest: dict) -> list[str]:
    directory = ROOT / "datasets" / dataset_type / dataset
    if not directory.is_dir():
        return []
    curves = sorted(item.name for item in directory.iterdir() if (item / "test.npy").is_file())
    first = (manifest.get("first_score") or {}).get("curve")
    preferred = [first] if first in curves else []
    return list(dict.fromkeys(preferred + [c for c in manifest.get("scored_curves", []) if c in curves] + curves))


def parse_config(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        import toml
        return toml.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def classify_mode(method: str) -> tuple[str, str]:
    if method in EXTERNAL:
        return "external-state", EXTERNAL[method]
    if method in GRAPH_OR_GLOBAL:
        return "global-prepare", "adapter builds graph or global reference during fit or scoring"
    if method in DIRECT:
        return "direct-score", "adapter has a no-op training phase"
    return "fit-prefix", "BaseMethod train_valid_phase contract"


def inventory(benchmark_path: Path) -> dict:
    benchmark = load_json(benchmark_path)
    methods = benchmark["methods"]
    results = benchmark["results"]
    first_result: dict[str, dict] = {}
    method_results = {}
    for index, result in enumerate(results):
        first_result.setdefault(result["method"], (index, result))
        method_results.setdefault(result["method"], []).append(
            {"dataset": result["dataset"], "schema": result["schema"], "index": index})
    registry = parse_config(ROOT / "envs/registry.toml").get("envs", {})
    rows = []
    for entry in methods:
        method = entry["id"]
        result_index, result = first_result[method]
        online_manifest = ROOT / result["manifest"] if result.get("manifest") else None
        retained = load_json(online_manifest) if online_manifest and online_manifest.is_file() else {}
        schema = result.get("schema", "naive")
        dataset = result.get("dataset", "")
        dataset_type = result.get("dataset_type") or ("MTS" if schema == "mts" else "UTS")
        source = method_source(method)
        config = METHODS_ROOT / method / "config.toml"
        config_path = config if config.is_file() else None
        mode, mode_reason = classify_mode(method)
        cfg = parse_config(config_path)
        params = dict(cfg.get("Model_Params", {}).get("Default", {}))
        params.update(cfg.get("Model_Params", {}).get(dataset, {}))
        data_params = {"preprocess": "raw", "diff_order": 0, **cfg.get("Data_Params", {})}
        paper_file = METHODS_ROOT / method / "paper/paper.md"
        paper = PAPER_SETTINGS.get((method, dataset), PAPER_SETTINGS.get((method, "*")))
        paper_source = None
        if paper and paper_file.is_file():
            line, paper_model_params, paper_data_params = paper
            params.update(paper_model_params)
            data_params.update(paper_data_params)
            paper_source = f"{paper_file.relative_to(ROOT)}:{line}"
        window_param = WINDOW_ALIASES.get(method) or next((key for key in ("window_size", "seq_len", "p", "window", "win_size", "input_len",
                                            "slide_win", "lookback", "context_length", "subsequence_length",
                                            "window_length", "input_window", "context_window", "patch_size",
                                            "seq_in_len", "sequence_length", "seq_length", "x_length")
                             if key in params), None)
        window = params.get(window_param, 32)
        try:
            window = max(4, int(window))
        except (TypeError, ValueError):
            window = 32
        curves = curve_order(dataset_type, dataset, retained)
        env_name, env_entry = next(((name, item) for name, item in registry.items()
                                    if method in item.get("methods", [])), ("torch2", {}))
        env_dir = ROOT / env_entry.get("project", f"envs/{env_name}")
        preferred = [env_dir / name / "bin/python" for name in (".venv", "venv")]
        fallback = TORCH2_PYTHON
        python = next((p for p in preferred if p.is_file()), fallback)
        paper_dir = METHODS_ROOT / method / "paper"
        paper_files = sorted(str(path.relative_to(ROOT)) for path in paper_dir.glob("*") if path.is_file()) if paper_dir.is_dir() else []
        rows.append({
            "method_id": method,
            "method_name": entry.get("name", method),
            "schema": schema,
            "dataset": dataset,
            "dataset_type": dataset_type,
            "source": str(source.relative_to(ROOT)) if source else None,
            "source_present": source is not None,
            "config_source": str(config_path.relative_to(ROOT)) if config_path else "EasyTSAD defaults",
            "paper_config_source": paper_source,
            "config_present": config_path is not None,
            "config_sha256": sha256(config_path) if config_path else None,
            "source_sha256": sha256(source) if source else None,
            "params": params,
            "data_params": data_params,
            "preprocess_source": (paper_source if paper and paper[2] and paper_source else
                                  str(config_path.relative_to(ROOT)) + "#Data_Params"
                                  if config_path and cfg.get("Data_Params") else
                                  "EasyTSAD BaseSchema raw / diff_order=0, plus adapter-internal preprocessing"),
            "paper_files": paper_files,
            "online_first": {"schema": schema, "dataset": dataset, "dataset_type": dataset_type,
                             "result_index": result_index, "manifest": result.get("manifest")},
            "dataset_order": method_results[method],
            "curve_order": curves,
            "curve": curves[0] if curves else None,
            "window_length": window,
            "window_param": window_param,
            "window_stride": {k: v for k, v in params.items() if "stride" in k or k in ("step_size", "seq_step")},
            "window_order": {"split": "test", "index": 0, "start": 0, "end": window,
                             "end_exclusive": True,
                             "raw_test_end": window * data_params.get("median_downsample", 1)},
            "python": str(python),
            "requested_environment": env_name,
            "environment_fallback": python not in preferred,
            "mode": mode,
            "mode_reason": mode_reason,
        })
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "benchmark_sha256": sha256(benchmark_path),
        "benchmark_path": str(benchmark_path),
        "method_count": len(rows),
        "methods": rows,
    }


def inventory_markdown(data: dict) -> str:
    lines = [
        "# 探测核验配置来源盘点",
        "",
        f"生成时间：`{data['generated_at']}`，HEAD：`{data['head']}`。",
        "",
        "数据集顺序取自固定的榜单 JSON。曲线优先采用结果 manifest 的首条打分记录，其次采用已打分曲线清单，其余按名称排序。目标窗口从测试划分的第 0 点开始，长度取方法配置中的模型窗口，缺省为 32 点。",
        "",
        "| method_id | schema | dataset | curve | window | mode | config_source | paper_config_source |",
        "| --- | --- | --- | --- | ---: | --- | --- | --- |",
    ]
    for row in data["methods"]:
        lines.append("| {method_id} | {schema} | {dataset} | {curve} | {window_length} | {mode} | {config_source} | {paper_config_source} |".format(**row))
    lines.extend(["", f"方法数：**{data['method_count']}**。原始 benchmark SHA-256：`{data['benchmark_sha256']}`。", ""])
    return "\n".join(lines)


def build_child_spec(row: dict, artifact_dir: Path, seed: int, timeout: int) -> dict:
    spec = dict(row)
    spec.update({"root": str(ROOT), "artifact_dir": str(artifact_dir), "seed": seed, "timeout": timeout})
    spec.update(target_start=0, target_end=row["window_length"], warmup_start=0,
                warmup_end=prefix_budget(row))
    return spec


def prefix_budget(spec: dict) -> int:
    required = spec["params"].get("train_length", 0) if spec["method_id"] == "Torsk" else 0
    return max(spec["window_length"] * 4, 256, required)


def child_command(spec: dict, spec_path: Path) -> list[str]:
    return [spec["python"], "-B", "-u", str(Path(__file__).resolve()), "--child", str(spec_path)]


def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def warmed_attempt(spec, spec_path, workdir, stdout_path, stderr_path, env):
    """Amortize shared dependency imports. Each method still runs in its own process."""
    worker = getattr(WORKER_LOCAL, "process", None)
    if worker is None or worker.poll() is not None:
        cache = Path(spec["artifact_dir"]) / "bootstrap"
        cache.mkdir(exist_ok=True)
        env = dict(env, XDG_CACHE_HOME=str(cache))
        with (cache / "stderr.log").open("a", encoding="utf-8") as stderr:
            worker = subprocess.Popen(
                [spec["python"], "-B", "-u", str(Path(__file__).resolve()), "--warm-worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                cwd=cache, env=env, text=True, start_new_session=True,
            )
        WORKER_LOCAL.process = worker
        if worker.stdout.readline().strip() != "ready":
            raise RuntimeError("probe bootstrap failed")
    request = [str(p) for p in (spec_path, workdir, stdout_path, stderr_path)]
    started = time.monotonic()
    worker.stdin.write(json.dumps(request) + "\n")
    worker.stdin.flush()
    reply = worker.stdout.readline()
    if not reply:
        raise RuntimeError("probe worker disconnected")
    returncode = int(reply)
    if returncode == 124:
        raise subprocess.TimeoutExpired(str(spec_path), spec["timeout"])
    return returncode, time.monotonic() - started


def warm_worker() -> int:
    import numpy
    import torch
    from EasyTSAD.DataFactory import TSData, MTSData
    from EasyTSAD.Evaluations.Protocols.PointPrc import PointPrc

    torch.set_num_threads(1)
    print("ready", flush=True)
    for line in sys.stdin:
        spec_path, workdir, stdout, stderr = json.loads(line)
        spec = load_json(Path(spec_path))
        pid = os.fork()
        if pid == 0:
            os.setsid()
            os.chdir(workdir)
            for descriptor, path in ((1, stdout), (2, stderr)):
                log = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                os.dup2(log, descriptor)
                os.close(log)
            try:
                parent_run(spec)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        deadline = time.monotonic() + spec["timeout"]
        while True:
            finished, status = os.waitpid(pid, os.WNOHANG)
            if finished:
                print(os.waitstatus_to_exitcode(status), flush=True)
                break
            if time.monotonic() >= deadline:
                kill_group(pid)
                os.waitpid(pid, 0)
                print(124, flush=True)
                break
            time.sleep(0.05)
    return 0


def run_child(spec: dict, method_dir: Path, timeout: int) -> dict:
    method_dir.mkdir(parents=True, exist_ok=True)
    spec_path = method_dir / "child-spec.json"
    write_json(spec_path, spec)
    stdout_path = method_dir / "stdout.log"
    stderr_path = method_dir / "stderr.log"
    workdir = method_dir / "work"
    workdir.mkdir(exist_ok=True)
    started = time.monotonic()
    status = "failed"
    child_result = None
    exception = None
    reason = "child_failed"
    try:
        env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                   TOKENIZERS_PARALLELISM="false", PYTHONHASHSEED=str(spec["seed"]),
                   XDG_CACHE_HOME=str(workdir / "cache"))
        if spec.get("warm_imports") and Path(spec["python"]) == TORCH2_PYTHON:
            stdout_path.touch()
            stderr_path.touch()
            returncode, elapsed_method = warmed_attempt(spec, spec_path, workdir, stdout_path, stderr_path, env)
            started = time.monotonic() - elapsed_method
        else:
            with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
                with subprocess.Popen(child_command(spec, spec_path), cwd=workdir, stdout=stdout, stderr=stderr,
                                      env=env, start_new_session=True) as process:
                    try:
                        returncode = process.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        kill_group(process.pid)
                        raise
        text = stdout_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        if text:
            try:
                child_result = json.loads(text[-1])
            except json.JSONDecodeError:
                child_result = None
        if returncode != 0:
            status = "failed"
            exception = f"child_exit_{returncode}"
        elif isinstance(child_result, dict):
            status = child_result.get("status", "failed")
            exception = child_result.get("exception")
        else:
            exception = "child produced no JSON result"
    except subprocess.TimeoutExpired:
        status = "timeout"
        reason = "timeout"
        exception = f"TimeoutExpired: method exceeded {timeout}s"
    except FileNotFoundError as error:
        reason = "dependency_unavailable"
        exception = f"{type(error).__name__}: {error}"
    except Exception as error:
        status = "failed"
        exception = f"{type(error).__name__}: {error}"
    elapsed = round(time.monotonic() - started, 3)
    stage_path = method_dir / "stages.json"
    manifest = dict(spec, reason=reason, score=0, score_sha256=None, **dict.fromkeys(SUBSCORES, 0))
    if stage_path.is_file():
        progress = load_json(stage_path)
        manifest.update({key: progress[key] for key in (*SUBSCORES, "stage") if key in progress})
    manifest.update(child_result or {})
    manifest.update({
        "status": status,
        "finished_at": utc_now(),
        "duration_s": elapsed,
        "timeout": timeout,
        "stdout": str(stdout_path.relative_to(Path(spec["artifact_dir"]))),
        "stderr": str(stderr_path.relative_to(Path(spec["artifact_dir"]))),
        "exception": exception,
    })
    manifest["score"] = sum(manifest[key] for key in SUBSCORES)
    order = ("entry", "fit_score", "output_contract", "easytsad_evaluation")
    stage_map = {"entry": 0, "data": 1, "fit_score": 1, "output_contract": 2, "easytsad_evaluation": 3}
    failed_at = stage_map.get(manifest.get("stage"), 0)
    manifest["subscores"] = {
        name: {"points": manifest[key], "reason": "ok" if manifest[key] else
               manifest["reason"] if index <= failed_at else "prerequisite_failed"}
        for index, (name, key) in enumerate(zip(order, SUBSCORES))
    }
    manifest["log_sha256"] = {"stdout": sha256(stdout_path), "stderr": sha256(stderr_path)}
    manifest["result_sha256"] = hashlib.sha256(json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    write_json(method_dir / "manifest.json", manifest)
    return manifest


def parent_run(spec: dict) -> dict:
    """Run one method inside the child process."""
    # This function is intentionally a separate process entry point. Keeping
    # imports and model state out of the coordinator makes timeout recovery safe.
    root = Path(spec["root"])
    method = spec["method_id"]
    result = {
        "status": "failed",
        "entry_subscore": 0,
        "runtime_subscore": 0,
        "output_subscore": 0,
        "easytsad_subscore": 0,
        "score": 0,
        "reason": None,
        "exception": None,
        "raw_score_shape": None,
        "aligned_score_shape": None,
        "score_sha256": None,
        "metric": None,
    }
    started = time.monotonic()
    method_dir = Path(spec["artifact_dir"]) / "methods" / method

    def stage(name):
        result["stage"] = name
        write_json(method_dir / "stages.json", {key: result[key] for key in (*SUBSCORES, "stage")})
        print(f"[{method}] {name}", flush=True)

    stage("entry")
    try:
        import numpy as np
        import toml
        from EasyTSAD.Controller.PathManager import PathManager
        from EasyTSAD.DataFactory.TSData import TSData
        from EasyTSAD.DataFactory.MTSData import MTSData

        random.seed(spec["seed"])
        np.random.seed(spec["seed"])
        torch = None
        if spec["mode"] != "direct-score" and importlib.util.find_spec("torch") is not None:
            try:
                import torch
                torch.manual_seed(spec["seed"])
                torch.set_num_threads(1)
            except Exception:
                torch = None

        source = root / spec["source"] if spec.get("source") else None
        if source is None or not source.is_file():
            result["reason"] = "source_missing"
            print(json.dumps(result, ensure_ascii=False))
            return result
        module_name = f"EasyTSAD.Methods.{method}.{source.stem}"
        module = importlib.import_module(module_name)
        cls = getattr(module, method)
        params = dict(spec["params"])
        # One-step probe budget. Every override is recorded in the method
        # manifest while the source config remains the provenance source.
        overrides = {}
        for key in ("epochs", "num_epochs", "train_epochs", "n_epochs", "max_epochs", "itr", "warmup_epochs"):
            if key in params:
                params[key] = 1
                overrides[key] = 1
        for key, maximum in (("batch_size", 32), ("n_jobs", 1), ("num_workers", 0)):
            if key in params:
                try:
                    params[key] = max(0 if key == "num_workers" else 1, min(int(params[key]), maximum))
                    overrides[key] = params[key]
                except (TypeError, ValueError):
                    pass
        result["probe_overrides"] = overrides
        os.environ["HF_HUB_OFFLINE"] = "1"
        instance = cls(params)
        result["entry_subscore"] = 25
        stage("data")

        gcfg = toml.load(root / "EasyTSAD/Controller/GlobalCfg.toml")
        PathManager.del_instance()
        pm = PathManager(gcfg)
        pm.load_dataset_path(str(root / "datasets"))
        dtype = spec["dataset_type"]
        curve = spec["curve"]
        if curve is None:
            raise FileNotFoundError(f"dataset curve missing: {dtype}/{spec['dataset']}")
        data_cls = MTSData if dtype == "MTS" else TSData
        data = data_cls.buildfrom(dtype, spec["dataset"], curve)
        downsample = spec["data_params"].get("median_downsample", 1)
        raw_train_length = len(data.train)
        if downsample > 1:
            for split in ("train", "test"):
                values = getattr(data, split)
                labels = getattr(data, split + "_label").reshape(-1)
                stop = len(values) // downsample * downsample
                setattr(data, split, np.median(values[:stop].reshape(
                    (-1, downsample, *values.shape[1:])), axis=1))
                setattr(data, split + "_label", labels[:stop].reshape(-1, downsample).max(axis=1))
        preprocess = spec["data_params"]["preprocess"]
        diff_order = spec["data_params"]["diff_order"]
        window = int(spec["window_length"])
        target_end = min(len(data.test), window)
        if target_end != window:
            raise ValueError(f"first window needs {window} points, test has {len(data.test)}")
        warmup_end = min(len(data.train), prefix_budget(spec))
        history_len = min(window, warmup_end)
        history = np.asarray(data.train[-history_len:]).copy()
        data.test = np.concatenate((history, data.test[:target_end]), axis=0)
        data.test_label = np.concatenate((np.zeros(history_len), np.asarray(data.test_label[:target_end]).reshape(-1)))
        data.train = np.asarray(data.train[:warmup_end]).copy()
        data.valid = np.asarray(data.train).copy()
        data.train_label = np.asarray(data.train_label[:warmup_end]).copy()
        data.valid_label = np.asarray(data.train_label).copy()
        if isinstance(diff_order, int) and diff_order > 0:
            data.differential(diff_order)
        if preprocess == "min-max":
            data.min_max_norm()
        elif preprocess == "z-score":
            data.z_score_norm()
        elif preprocess not in ("raw", None):
            raise ValueError(f"unsupported preprocess {preprocess!r}")
        result.update({"warmup_start": 0, "warmup_end": warmup_end, "target_start": 0,
                       "target_end": target_end, "target_length": target_end,
                       "context_train_start": raw_train_length // downsample - history_len,
                       "context_train_end": raw_train_length // downsample,
                       "raw_target_end": target_end * downsample, "raw_warmup_end": warmup_end * downsample,
                       "preprocess_applied": preprocess, "diff_order": diff_order,
                       "score_input_shape": list(data.test.shape)})

        mode = spec["mode"]
        stage("fit_score")
        if method == "VANAD" and not any((source.parent / "runtime/checkpoints").glob("*.pth")):
            raise FileNotFoundError("VANAD pretrained MAE checkpoint is absent")
        if mode != "direct-score":
            from EasyTSAD.Methods import BaseMethod
            if (spec["schema"] == "all_in_one"
                    and type(instance).train_valid_phase_all_in_one is not BaseMethod.train_valid_phase_all_in_one):
                instance.train_valid_phase_all_in_one({curve: data})
            else:
                instance.train_valid_phase(data)
        instance.test_phase(data)
        result["runtime_subscore"] = 25
        stage("output_contract")
        raw = np.asarray(instance.anomaly_score())
        result["raw_score_shape"] = list(raw.shape)
        if raw.ndim != 1 or raw.dtype.kind not in "iuf":
            raise ValueError(f"expected EasyTSAD 1-D time scores, got {raw.shape} {raw.dtype}")
        if not (target_end <= len(raw) <= len(data.test)):
            raise ValueError(f"{len(raw)} scores cannot cover target of {target_end} in input of {len(data.test)}")
        if not np.isfinite(raw).all():
            raise ValueError("anomaly score contains non-finite values")
        scores = raw[-target_end:]
        result["score_alignment"] = "EasyTSAD right alignment, excluding train context"
        result["aligned_score_shape"] = list(scores.shape)
        result["output_subscore"] = 25
        score_file = Path(spec["artifact_dir"]) / "methods" / method / "score.npy"
        score_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(score_file, scores, allow_pickle=False)
        result["score_sha256"] = sha256(score_file)
        result["score_file"] = str(score_file.relative_to(Path(spec["artifact_dir"])))

        stage("easytsad_evaluation")
        from EasyTSAD.Evaluations.Protocols.PointPrc import PointPrc
        labels = np.asarray(data.test_label[-target_end:]).reshape(-1).astype(float)
        saved_scores = np.load(score_file, allow_pickle=False)
        metric = PointPrc().calc(saved_scores, labels, (0, 0))
        result["metric"] = {key: float(value) for key, value in metric.to_dict().items()}
        result["positive_labels"] = int((labels > 0.5).sum())
        result["easytsad_subscore"] = 25
        result["runtime_subscore"] = 25
        result["status"] = "success"
        result["score"] = 100
        result["reason"] = "ok"
    except Exception as error:
        result["exception"] = f"{type(error).__name__}: {error}"
        if isinstance(error, (ImportError, ModuleNotFoundError)):
            result["reason"] = "dependency_unavailable"
        elif spec["mode"] == "external-state" and (
                isinstance(error, FileNotFoundError) or "huggingface" in str(error).lower()
                or "couldn't connect" in str(error).lower() or "cached files" in str(error).lower()):
            result["reason"] = "external_state_missing"
        else:
            result["reason"] = {"entry": "adapter_init_failed", "data": "data_prepare_failed",
                                "fit_score": "method_execution_failed", "output_contract": "output_contract_failed",
                                "easytsad_evaluation": "easytsad_evaluation_failed"}[result["stage"]]
        result["traceback"] = traceback.format_exc(limit=12)
    result["duration_s"] = round(time.monotonic() - started, 3)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return result


def summarize(artifact_dir: Path, manifests: list[dict], inventory_data: dict) -> dict:
    from collections import Counter
    scores = [int(m.get("score", 0) or 0) for m in manifests]
    state = load_json(artifact_dir / "run_state.json")
    completed_at = max(datetime.fromisoformat(m["finished_at"].replace("Z", "+00:00")) for m in manifests)
    started_at = datetime.fromisoformat(state["started_at"].replace("Z", "+00:00"))
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "artifact_dir": str(artifact_dir),
        "method_count": len(manifests),
        "attempt_count": len(manifests),
        "status_counts": dict(Counter(m.get("status", "failed") for m in manifests)),
        "mode_counts": dict(Counter(m.get("mode", "unknown") for m in manifests)),
        "failure_categories": dict(Counter(m.get("reason", "unknown") for m in manifests if m.get("status") != "success")),
        "subscore_distributions": {key: dict(Counter(int(m.get(key, 0) or 0) for m in manifests)) for key in ("entry_subscore", "runtime_subscore", "output_subscore", "easytsad_subscore")},
        "score_distribution": dict(Counter(scores)),
        "total_duration_s": round(sum(float(m.get("duration_s", 0) or 0) for m in manifests), 3),
        "wall_duration_s": (completed_at - started_at).total_seconds(),
        "resume_command": f"scripts/harness probe-verify --artifact-dir {artifact_dir} --resume"
                          f" --timeout {manifests[0]['timeout']} --seed {manifests[0]['seed']} --workers 2"
                          + (" --warm-imports" if any(m.get("warm_imports") for m in manifests) else ""),
        "inventory_sha256": sha256(artifact_dir / "inventory.json"),
        "benchmark_sha256_before": inventory_data["benchmark_sha256"],
    }


def publish_probe_scores(artifact_dir: Path, manifests: list[dict], source: Path, target: Path) -> dict:
    """Project the batch onto a release copy of the pinned public benchmark."""
    before = sha256(source)
    original = load_json(source)
    data = load_json(source)
    by_id = {item["method_id"]: item for item in manifests}
    if not set(by_id).issubset({method["id"] for method in data["methods"]}):
        raise ValueError("the public benchmark lacks one or more methods from the probe batch")
    for method in data["methods"]:
        record = by_id.get(method["id"])
        if record is None:
            continue
        method["probeVerificationScore"] = record["score"]
        method["probeVerification"] = {key: record[key] for key in ("reason", "dataset", "schema")}
    def formal_fields(benchmark):
        return {**benchmark, "methods": [
            {key: value for key, value in method.items() if key not in {"probeVerificationScore", "probeVerification"}}
            for method in benchmark["methods"]
        ]}
    if formal_fields(data) != formal_fields(original):
        raise ValueError("projection would change formal benchmark data")
    write_json(target, data)
    def component_hash(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()
    publish = {"schema_version": 1, "generated_at": utc_now(),
               "pinned_benchmark": str(source), "pinned_sha256": before,
               "public_benchmark": str(target), "public_sha256": sha256(target),
               "formal_results_sha256": component_hash(original["results"]),
               "formal_reproduction_sha256": component_hash(
                   {method["id"]: method.get("reproduction") for method in original["methods"]}),
               "only_probe_fields_changed": True}
    write_json(artifact_dir / "public-score-update.json", publish)
    return publish


def run_coordinator(args: argparse.Namespace) -> int:
    if args.artifact_dir:
        artifact_dir = Path(args.artifact_dir).resolve()
    else:
        artifact_dir = ROOT / "leaderboard/artifacts" / ("probe-verify-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with (artifact_dir / ".probe.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Probe already running in {artifact_dir}")
            return 1
        return run_batch(args, artifact_dir)


def run_batch(args: argparse.Namespace, artifact_dir: Path) -> int:
    inventory_path = artifact_dir / "inventory.json"
    if inventory_path.exists():
        inventory_data = load_json(inventory_path)
    else:
        inventory_data = inventory(args.benchmark.resolve())
        write_json(inventory_path, inventory_data)
        (artifact_dir / "inventory.md").write_text(inventory_markdown(inventory_data), encoding="utf-8")
    if args.inventory_only:
        print(json.dumps({"artifact_dir": str(artifact_dir), "methods": inventory_data["method_count"], "inventory": str(inventory_path)}, ensure_ascii=False))
        return 0
    rows = inventory_data["methods"]
    if args.method:
        rows = [row for row in rows if row["method_id"] in set(args.method)]
    if args.limit:
        rows = rows[:args.limit]
    state_path = artifact_dir / "run_state.json"
    state = load_json(state_path) if state_path.exists() and args.resume else {"completed": [], "started_at": utc_now()}
    completed = set(state.get("completed", []))
    manifests = []
    pending = []
    for row in rows:
        method = row["method_id"]
        method_dir = artifact_dir / "methods" / method
        manifest_path = method_dir / "manifest.json"
        if args.resume and manifest_path.exists():
            manifests.append(load_json(manifest_path))
            completed.add(method)
            continue
        spec = build_child_spec(row, artifact_dir, args.seed, args.timeout)
        spec["warm_imports"] = args.warm_imports
        pending.append((row, spec, method_dir))
    workers = max(1, min(int(args.workers), 2))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for row, spec, method_dir in pending:
            print(f"[probe] {row['method_id']} {row['schema']}/{row['dataset']} mode={row['mode']}", flush=True)
            futures[executor.submit(run_child, spec, method_dir, args.timeout)] = row["method_id"]
        for future in as_completed(futures):
            method = futures[future]
            manifest = future.result()
            manifests.append(manifest)
            completed.add(method)
            write_json(state_path, {"schema_version": 1, "started_at": state.get("started_at", utc_now()), "updated_at": utc_now(), "completed": sorted(completed), "total": len(inventory_data["methods"]), "resume_command": f"scripts/harness probe-verify --artifact-dir {artifact_dir} --resume"})
    # On a filtered run, include existing method manifests in the summary.
    all_manifests = []
    for row in inventory_data["methods"]:
        path = artifact_dir / "methods" / row["method_id"] / "manifest.json"
        if path.exists():
            all_manifests.append(load_json(path))
    if len(all_manifests) == len(inventory_data["methods"]):
        summary = summarize(artifact_dir, all_manifests, inventory_data)
        write_json(artifact_dir / "summary.json", summary)
        if args.publish_scores:
            publish_probe_scores(artifact_dir, all_manifests,
                                 (args.projection_source or Path(inventory_data["benchmark_path"])).resolve(),
                                 args.publish_scores.resolve())
        lines = ["# 探测核验得分实验报告", "", f"方法尝试 {summary['attempt_count']}/{summary['method_count']}",
                 f"实际经过 {summary['wall_duration_s']:.0f} 秒，逐方法耗时之和 {summary['total_duration_s']} 秒",
                 "", "## 四项子分分布", "", "| 子项 | 0 分 | 25 分 |", "| --- | ---: | ---: |"]
        labels = ("入口可用", "最小运行完成", "输出契约通过", "EasyTSAD 可评估")
        for label, key in zip(labels, SUBSCORES):
            counts = summary["subscore_distributions"][key]
            lines.append(f"| {label} | {counts.get(0, 0)} | {counts.get(25, 0)} |")
        lines.extend(["", "## 总分分布", "", "| score | count |", "| ---: | ---: |"])
        lines.extend(f"| {score} | {count} |" for score, count in sorted(summary["score_distribution"].items(), key=lambda item: int(item[0])))
        lines.extend(["", "## 失败分类", "", "| reason | count |", "| --- | ---: |"])
        lines.extend(f"| {reason} | {count} |" for reason, count in sorted(summary["failure_categories"].items()))
        lines.extend(["", "## 运行模式", "", "| mode | count |", "| --- | ---: |"])
        lines.extend(f"| {mode} | {count} |" for mode, count in sorted(summary["mode_counts"].items()))
        lines.extend(["", f"断点续跑：`{summary['resume_command']}`", ""])
        (artifact_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
        print(json.dumps({"artifact_dir": str(artifact_dir), "summary": str(artifact_dir / "summary.json"), "attempts": len(all_manifests)}, ensure_ascii=False))
    else:
        print(json.dumps({"artifact_dir": str(artifact_dir), "attempts": len(all_manifests), "total": len(inventory_data["methods"]), "resume_command": f"scripts/harness probe-verify --artifact-dir {artifact_dir} --resume"}, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK,
                        help="use a pinned benchmark snapshot for first-result ordering")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--publish-scores", type=Path, metavar="OUTPUT",
                        help="project scores onto a copy of the pinned public benchmark after a complete batch")
    parser.add_argument("--projection-source", type=Path, metavar="INPUT",
                        help="optional source snapshot for projection only; does not change the probe order")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--method", action="append")
    parser.add_argument("--workers", type=int, default=1, help="low parallelism for independent method subprocesses (max 2)")
    parser.add_argument("--child")
    parser.add_argument("--warm-imports", action="store_true",
                        help="share imports in the default torch2 environment on Linux")
    parser.add_argument("--warm-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warm_worker:
        return warm_worker()
    if args.child:
        spec = load_json(Path(args.child))
        parent_run(spec)
        return 0
    return run_coordinator(args)


if __name__ == "__main__":
    raise SystemExit(main())
