"""Load EasyTSAD/Harness/config.toml and derive subprocess environments."""
from __future__ import annotations

import json
import contextlib
import fcntl
import shutil
import tempfile
import time
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from urllib.parse import urlsplit

HARNESS_DIR = Path(__file__).resolve().parents[1]          # EasyTSAD/Harness
ROOT = HARNESS_DIR.parents[1]                               # Live-EasyTSAD repo root
CONFIG_PATH = Path(os.environ.get("TSAD_HARNESS_CONFIG", HARNESS_DIR / "config.toml"))
LOCAL_CONFIG_PATH = Path(os.environ.get("TSAD_HARNESS_LOCAL_CONFIG", HARNESS_DIR / "config.local.toml"))


def runtime_tmp_root() -> Path:
    return ROOT / "runtime" / "tmp"


def runtime_cache_root() -> Path:
    return ROOT / "runtime" / "cache"


def isolated_subprocess_env(base_env=None, *, tmp_dir=None, cache_root=None):
    """Replace ambient temporary and cache paths with repository-local paths."""
    tmp = Path(tmp_dir or runtime_tmp_root()).resolve()
    cache = Path(cache_root or runtime_cache_root()).resolve()
    root = (ROOT / "runtime").resolve()
    if not tmp.is_relative_to((root / "tmp").resolve()) or not cache.is_relative_to((root / "cache").resolve()):
        raise ValueError("subprocess temporary and cache directories must be project-local")
    env = dict(os.environ if base_env is None else base_env)
    tmp.mkdir(parents=True, exist_ok=True)
    for name in ("TMPDIR", "TEMP", "TMP"):
        env[name] = str(tmp)
    for name, child in {"XDG_CACHE_HOME": "xdg", "HF_HOME": "huggingface", "TORCH_HOME": "torch", "MPLCONFIGDIR": "matplotlib", "UV_CACHE_DIR": "uv"}.items():
        path = cache / child
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@contextlib.contextmanager
def runtime_scratch(kind):
    """Own a locked scratch directory until all its work is complete."""
    parent = runtime_tmp_root() / kind
    parent.mkdir(parents=True, exist_ok=True)
    # The shared parent lock closes the creation versus scavenging race.
    with (runtime_tmp_root() / ".gc.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        scratch = Path(tempfile.mkdtemp(prefix="tsad-" + kind + "-", dir=parent))
        lock = (scratch / ".lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        fcntl.flock(guard, fcntl.LOCK_UN)
    try:
        yield scratch
    finally:
        with (runtime_tmp_root() / ".gc.lock").open("a+") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            shutil.rmtree(scratch, ignore_errors=True)
            lock.close()


def reclaim_runtime_scratch(ttl_seconds=86400):
    """Remove only old, unlocked scratch directories owned by this factory."""
    root = runtime_tmp_root()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".gc.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        for kind in ("fast-probe", "verify-dynamic", "bundle"):
            parent = root / kind
            if parent.is_symlink() or not parent.is_dir():
                continue
            for path in parent.glob("tsad-" + kind + "-*"):
                try:
                    if path.is_symlink() or not path.is_dir() or time.time() - path.stat().st_mtime < ttl_seconds:
                        continue
                    lock_path = path / ".lock"
                    if lock_path.is_symlink():
                        continue
                    if not lock_path.exists():
                        shutil.rmtree(path)
                        continue
                    if not lock_path.is_file():
                        continue
                    with lock_path.open("r+") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        shutil.rmtree(path)
                except FileNotFoundError:
                    continue


def uv_subprocess_env(env: dict, settings: dict) -> dict:
    """Apply explicitly configured uv network settings without changing other subprocesses."""
    result = dict(env)
    fields = {"default_index": "UV_DEFAULT_INDEX", "extra_index_url": "UV_EXTRA_INDEX_URL",
              "http_timeout": "UV_HTTP_TIMEOUT", "concurrent_downloads": "UV_CONCURRENT_DOWNLOADS",
              "native_tls": "UV_NATIVE_TLS"}
    for key, variable in fields.items():
        if key not in settings:
            continue
        value = settings[key]
        if key == "native_tls":
            if type(value) is not bool:
                raise HarnessError("uv.native_tls must be a boolean")
            value = str(value).lower()
        elif key in ("http_timeout", "concurrent_downloads"):
            if type(value) is not int or value < 1:
                raise HarnessError(f"uv.{key} must be a positive integer")
            value = str(value)
        elif not isinstance(value, str) or not value.strip():
            raise HarnessError(f"uv.{key} must be a nonempty string")
        result[variable] = value
    if "bypass_proxy" in settings:
        if type(settings["bypass_proxy"]) is not bool:
            raise HarnessError("uv.bypass_proxy must be a boolean")
        if settings["bypass_proxy"]:
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                result.pop(name, None)
            result.update(NO_PROXY="*", no_proxy="*")
    return result


class HarnessError(RuntimeError):
    pass


class GPUSelectionError(HarnessError):
    """An invalid or unavailable physical GPU selection."""


@dataclass(frozen=True)
class Config:
    raw: dict

    def __getitem__(self, key: str) -> dict:
        return self.raw[key]

    def path(self, section: str, key: str) -> Path:
        p = Path(os.path.expanduser(self.raw[section][key]))
        return p if p.is_absolute() else ROOT / p

    @property
    def tasks_dir(self) -> Path:
        return self.path("paths", "tasks_dir")

    @property
    def dsh_home(self) -> Path:
        override = os.environ.get("TSAD_HARNESS_RUNTIME")
        if override:
            runtime = Path(override).expanduser()
            return (runtime if runtime.is_absolute() else ROOT / runtime) / "dsh"
        return self.path("paths", "dsh_home")

    @property
    def methods_dir(self) -> Path:
        return self.path("paths", "methods_dir")

    @property
    def dsh_bin(self) -> Path:
        return ROOT / "envs" / "harness" / "venv" / "bin" / "dsh"

    @property
    def python_bin(self) -> Path:
        return ROOT / "envs" / "harness" / "venv" / "bin" / "python"

    # ------------------------------------------------------------------ secrets
    def api_key(self) -> str:
        """Key from $api_key_env (the var the user exports), $dsh_key_env, or api_key_file."""
        llm = self.raw["llm"]
        key = os.environ.get(llm["api_key_env"], "") or os.environ.get(self.dsh_key_env, "")
        if not key and llm.get("api_key_file"):
            f = Path(os.path.expanduser(llm["api_key_file"]))
            if f.exists():
                if llm.get("api_key_file_format", "json") == "text":
                    key = f.read_text().strip()
                else:
                    key = json.loads(f.read_text()).get(llm.get("api_key_file_field", "OPENAI_API_KEY"), "")
        if not key:
            raise HarnessError(f"no API key: export ${llm['api_key_env']} (the harness hands it to dsh as "
                               f"${self.dsh_key_env}) or configure proxy.secrets_path")
        return key

    @property
    def dsh_key_env(self) -> str:
        """Var name used inside dsh; must match DSH's scrub regex so children never see it."""
        return self.raw["llm"].get("dsh_key_env", "YYT_API_KEY")

    def _drop_secrets(self, env: dict) -> dict:
        """Remove the API key (source var, dsh var, and any var holding the same value)."""
        names = (self.raw["llm"]["api_key_env"], self.dsh_key_env)
        values = {os.environ.get(n) for n in names} - {None, ""}
        return {k: v for k, v in env.items() if k not in names and v not in values}

    # -------------------------------------------------------------- environment
    def network_env(self, base: dict | None = None) -> dict:
        """Environment with NO_PROXY extended by the configured direct hosts; never carries the API key."""
        env = dict(os.environ if base is None else base)
        hosts = list(self.raw["network"].get("direct_hosts", []))
        llm = self.raw["llm"]
        if llm.get("bypass_proxy") and (proxy := urlsplit(llm.get("base_url", "")).hostname):
            hosts.append(proxy)
        for var in ("NO_PROXY", "no_proxy"):
            cur = [h for h in env.get(var, "").split(",") if h]
            env[var] = ",".join(dict.fromkeys(cur + hosts))
        if self.raw["network"].get("drop_socks_proxy", True):
            for var in ("ALL_PROXY", "all_proxy"):
                if env.get(var, "").startswith("socks"):
                    env.pop(var)
        env["TSAD_ROOT"] = str(ROOT)
        return isolated_subprocess_env(self._drop_secrets(env))

    def agent_env(self) -> dict:
        """Environment for the `dsh` process: network + API key + DSH paths."""
        key = self.api_key()
        env = {k: v for k, v in self.network_env().items() if v != key}
        env[self.dsh_key_env] = key
        env["DSH_HOME"] = str(self.dsh_home)
        env["DSH_PERMISSION_MODE"] = self.raw["dsh"]["permission_mode"]
        env["TQDM_DISABLE"] = env.get("TQDM_DISABLE", "1")
        return env

    @property
    def require_cuda(self) -> bool:
        return self.raw.get("eval", {}).get("require_cuda_execution") is True

    @property
    def gpu_allowlist(self) -> list[str]:
        return self.raw.get("host", {}).get("gpus", [])

    @cached_property
    def gpu_uuids(self) -> tuple[str, ...]:
        """Pin configured indices to the physical devices observed on first use."""
        if not self.gpu_allowlist:
            return ()
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            raise GPUSelectionError("Unable to resolve host.gpus with nvidia-smi") from None
        devices = {}
        for line in result.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 2 and fields[0].isdecimal() and fields[1].startswith("GPU-"):
                index, uuid = fields
                devices[index] = devices[uuid] = uuid
        if any(selector not in devices for selector in self.gpu_allowlist):
            raise GPUSelectionError("An entry in host.gpus does not identify an available physical GPU")
        uuids = tuple(devices[selector] for selector in self.gpu_allowlist)
        if len(uuids) != len(set(uuids)):
            raise GPUSelectionError("host.gpus selects a physical GPU more than once")
        return uuids


@lru_cache(maxsize=1)
def load() -> Config:
    with open(CONFIG_PATH, "rb") as f:
        raw = tomllib.load(f)
    local = {}
    if LOCAL_CONFIG_PATH.is_file():
        with LOCAL_CONFIG_PATH.open("rb") as f:
            local = tomllib.load(f)
    raw = _deep_merge(raw, local)
    host = raw.get("host", {})
    scheduler = raw.get("scheduler", {})
    gpus = host.get("gpus", [])
    if not isinstance(gpus, list) or any(not isinstance(gpu, str) or
            not re.fullmatch(r"(?:[0-9]+|GPU-[A-Za-z0-9-]+)", gpu) for gpu in gpus):
        raise HarnessError("host.gpus must be a list of GPU indices or physical UUIDs")
    evaluation = raw.setdefault("eval", {})
    if "require_cuda" in host and ("require_cuda" in local.get("host", {}) or
                                    "require_cuda_execution" not in evaluation):
        if type(host["require_cuda"]) is not bool:
            raise HarnessError("host.require_cuda must be a boolean")
        evaluation["require_cuda_execution"] = host["require_cuda"]
    interactive = raw.setdefault("interactive", {})
    budget = raw.setdefault("budget", {})
    mappings = {"max_jobs_per_gpu": "gpu_slots_per_device", "cpu_workers": "cpu_eval_slots"}
    for source, target in mappings.items():
        if source in scheduler and (source in local.get("scheduler", {}) or target not in interactive):
            if type(scheduler[source]) is not int or scheduler[source] < 1:
                raise HarnessError(f"scheduler.{source} must be a positive integer")
            interactive[target] = scheduler[source]
    for key in ("gpu_reserve_gb", "stall_timeout_min"):
        value = scheduler.get(key, 0)
        if type(value) not in (int, float) or not 0 <= value < float("inf"):
            raise HarnessError(f"scheduler.{key} must be a finite non-negative number")
    if type(scheduler.get("fail_fast_on_resource", False)) is not bool:
        raise HarnessError("scheduler.fail_fast_on_resource must be a boolean")
    if "stall_timeout_min" in scheduler and ("stall_timeout_min" in local.get("scheduler", {}) or
                                             "evaluation_progress_timeout_s" not in budget):
        budget["evaluation_progress_timeout_s"] = int(scheduler["stall_timeout_min"] * 60)
    proxy = raw.get("proxy", {})
    llm = raw.setdefault("llm", {})
    for key in ("base_url", "api_key_env", "bypass_proxy"):
        if key in proxy:
            llm[key] = proxy[key]
    if "secrets_path" in proxy:
        llm.update(api_key_file=proxy["secrets_path"], api_key_file_format="text")
    return Config(raw)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge local overrides without mutating the parsed default."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
