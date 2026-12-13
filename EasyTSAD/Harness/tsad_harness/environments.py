"""Method-local UV projects; the scheduler owns when installation may run."""
from __future__ import annotations

import contextlib
import csv
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

import tomlkit

from .config import ROOT, HarnessError, load
from .task import now


class EnvironmentStorageError(HarnessError):
    pass


class EnvironmentInstallError(HarnessError):
    pass


class EnvironmentNetworkError(HarnessError):
    """Transient uv network failure after local retries."""


class CudaWheelRepairError(HarnessError):
    pass


def _distribution_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


# ---------------------------------------------------------------- CUDA wheels
_KERNEL_IMAGE = re.compile(r"no kernel image is available", re.I)
# Highest sm_XY each official PyTorch CUDA wheel line supports natively. Newer
# device capabilities only run through forward compatibility when the wheel is
# built for the immediately previous major capability.
_CUDA_WHEEL_SM_CEILING = {
    "cu92": 61, "cu100": 70, "cu101": 70, "cu102": 70, "cu110": 70,
    "cu111": 80, "cu113": 80, "cu115": 86, "cu116": 86, "cu117": 86, "cu118": 90,
    "cu121": 90, "cu124": 90, "cu126": 90, "cu128": 100,
}
# Preferred official wheel indexes per torch minor line (download.pytorch.org).
# Lines absent here fall back to scanning the official index pages.
_TORCH_CUDA_PREFER = {
    (2, 8): ["cu128", "cu126"],
    (2, 7): ["cu128", "cu126", "cu118"],
    (2, 6): ["cu126", "cu124", "cu118"],
    (2, 5): ["cu124", "cu121", "cu118"],
    (2, 4): ["cu124", "cu121", "cu118"],
    (2, 3): ["cu121", "cu118"],
    (2, 2): ["cu121", "cu118"],
    (2, 1): ["cu121", "cu118"],
    (2, 0): ["cu118", "cu117"],
    (1, 13): ["cu117", "cu116"],
    (1, 12): ["cu116", "cu113"],
    (1, 11): ["cu115", "cu113"],
    (1, 10): ["cu113", "cu111"],
    (1, 9): ["cu111", "cu102"],
    (1, 8): ["cu111", "cu102"],
    (1, 7): ["cu110", "cu102"],
}
_TORCH_CUDA_BUILD = re.compile(r"torch-(\d+)\.(\d+)\.\d+%2B(cu\d+)-")
_TORCH_VERSION = re.compile(r"torch-((\d+)\.(\d+)\.\d+)")
_SM_CAPABILITY = re.compile(r"sm_(\d)(\d+)")
_PYTORCH_INDEX = "https://download.pytorch.org/whl"
_CUDA_PACKAGES = ("torch", "torchvision", "torchaudio")


def cuda_arch_mismatch(error) -> bool:
    return bool(_KERNEL_IMAGE.search(str(error)))


def _venv_python(venv: Path) -> Path | None:
    for candidate in (venv / "bin" / "python", venv / "Scripts" / "python.exe"):
        if candidate.exists():
            return candidate
    return None


def dedicated_runtime(task) -> Path | None:
    """Return the removable environment of an exclusively registered method."""
    project = task.method_dir / "environment"
    if project.is_symlink() or not (project / "uv.lock").is_file():
        return None
    registry = tomllib.loads((ROOT / "envs/registry.toml").read_text()).get("envs", {})
    name = "method_" + task.method
    entry = registry.get(name, {})
    if entry.get("methods") != [task.method] or not entry.get("project"):
        return None
    if ROOT / entry["project"] != project:
        return None
    if any(key != name and (
            task.method in other.get("methods", []) or
            other.get("project") and (ROOT / other["project"]).resolve() == project.resolve())
           for key, other in registry.items()):
        return None
    venv = project / ".venv"
    if not venv.is_symlink():
        return venv
    external_root = load()["paths"].get("method_env_root")
    if not external_root:
        return None
    target = (ROOT / Path(external_root).expanduser()).resolve() / name
    if target.is_symlink() or venv.resolve() != target:
        return None
    return target


def discard_runtime(task) -> str | None:
    """Drop installed packages, leaving the project and its reproducible lock."""
    runtime = dedicated_runtime(task)
    if runtime is not None and runtime.is_dir() and (runtime / "pyvenv.cfg").is_file():
        shutil.rmtree(runtime)
        return str(runtime)
    return None


def _probe_json(python: Path, code: str, timeout: float = 180) -> dict:
    process = subprocess.run([str(python), "-c", code], capture_output=True, text=True,
                             timeout=timeout, cwd=ROOT, env=load().network_env())
    for line in reversed(process.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    raise CudaWheelRepairError(
        f"CUDA probe failed ({process.returncode}): {(process.stderr or process.stdout)[-800:]}")


def torch_cuda_state(python: Path) -> dict:
    """Installed torch build and its supported sm capabilities, or error."""
    code = (
        "import json\n"
        "try:\n"
        " import torch\n"
        " print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda,\n"
        "  'arch_list': list(torch.cuda.get_arch_list()) if torch.cuda.is_available() or True else []}))\n"
        "except Exception as error:\n"
        " print(json.dumps({'error': f'{type(error).__name__}: {error}'}))\n")
    try:
        return _probe_json(python, code)
    except (CudaWheelRepairError, OSError, subprocess.SubprocessError) as error:
        return {"error": str(error)}


def gpu_capabilities() -> list[tuple[int, int]]:
    """(major, minor) compute capabilities of visible NVIDIA devices."""
    try:
        process = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, env=load().network_env())
    except (OSError, subprocess.SubprocessError):
        return []
    result = []
    for line in process.stdout.splitlines():
        line = line.strip()
        if re.fullmatch(r"\d+\.\d+", line):
            major, minor = (int(part) for part in line.split("."))
            result.append((major, minor))
    return result


def _arch_entries(arch_list) -> tuple[list[int], int | None]:
    """(sm codes, highest entry). Entries like sm_86 / compute_86 / sm_90a."""
    supported = []
    for entry in arch_list or []:
        match = re.fullmatch(r"(?:sm|compute)_(\d)(\d+)[a-z]?", str(entry).strip())
        if match:
            supported.append(int(match.group(1)) * 10 + int(match.group(2)))
    return supported, (max(supported) if supported else None)


def wheel_supports(arch_list, capability) -> bool:
    """A wheel runs (major, minor) natively or via forward compatibility."""
    supported, highest = _arch_entries(arch_list)
    if highest is None:
        return False
    major, minor = capability
    value = major * 10 + minor
    return value in supported or highest >= value


def _installed_torch(state: dict) -> tuple[int, int] | None:
    match = re.match(r"(\d+)\.(\d+)\.", state.get("torch") or "")
    return (int(match.group(1)), int(match.group(2))) if match else None


def _cuda_ceiling(build: str) -> int | None:
    """Highest natively supported sm_XY for a cuXY(Z) wheel line (11.6→86, 12.6→90)."""
    return _CUDA_WHEEL_SM_CEILING.get(build or "")


def _available_cuda_builds(torch_version: tuple[int, int], *, fetch) -> list[str]:
    """Official cuNNN wheel lines shipping this torch minor version, newest first."""
    candidates = list(_TORCH_CUDA_PREFER.get(torch_version, []))
    if not candidates:
        try:
            body = fetch(f"{_PYTORCH_INDEX}/torch/")
        except Exception:
            return []
        seen = {}
        for major, minor, build in _TORCH_CUDA_BUILD.findall(body):
            if (int(major), int(minor)) == torch_version:
                seen.setdefault(build, None)
        candidates = sorted(seen, key=lambda item: int(item[2:]), reverse=True)
    return candidates


def select_cuda_index(state: dict, capabilities, *, fetch) -> tuple[str, tuple[int, int]]:
    """Pick the official CUDA wheel index for the installed torch and host GPUs."""
    torch_version = _installed_torch(state)
    if torch_version is None:
        raise CudaWheelRepairError(
            f"Cannot parse the installed torch version from {state.get('torch')!r}")
    if not capabilities:
        raise CudaWheelRepairError("No NVIDIA compute capability could be discovered")
    needed = max(major * 10 + minor for major, minor in capabilities)
    current_ceiling = _cuda_ceiling(state.get("cuda"))
    failures = []
    for build in _available_cuda_builds(torch_version, fetch=fetch):
        ceiling = _cuda_ceiling(build)
        if ceiling is None or ceiling < needed:
            failures.append(f"{build} supports up to sm_{ceiling}")
            continue
        if current_ceiling is not None and ceiling <= current_ceiling:
            continue  # never move to an older/equal CUDA line
        current = "cu" + (state.get("cuda") or "").replace(".", "")
        if build == current:
            continue
        try:
            body = fetch(f"{_PYTORCH_INDEX}/{build}/torch/")
        except Exception as error:
            failures.append(f"{build} index unavailable: {error}")
            continue
        if not any((int(major), int(minor)) == torch_version
                   for major, minor, _ in _TORCH_CUDA_BUILD.findall(body)):
            failures.append(f"{build} ships no torch {torch_version[0]}.{torch_version[1]}.x wheel")
            continue
        return build, torch_version
    detail = "; ".join(failures) or "no candidate CUDA builds are known for this torch line"
    raise CudaWheelRepairError(
        f"No official CUDA wheel of torch {torch_version[0]}.{torch_version[1]}.x "
        f"supports sm_{needed} ({detail})")


def _http_fetcher(timeout=60):
    import urllib.request

    def fetch(url: str) -> str:
        request = urllib.request.Request(url, headers={"User-Agent": "tsad-harness"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    return fetch


def apply_cuda_wheel_source(pyproject: Path, build: str, torch_version) -> dict:
    """Point torch/vision/audio at the official PyTorch index for one CUDA line."""
    index_name = f"pytorch-{build}"
    text = pyproject.read_text()
    doc = tomlkit.parse(text)
    tool = doc.setdefault("tool", tomlkit.table(is_super_table=True))
    uv = tool.setdefault("uv", tomlkit.table(is_super_table=True))
    sources = uv.setdefault("sources", tomlkit.table(is_super_table=True))
    index = tomlkit.table()
    index.add("index", index_name)
    existing = {name: value.get("index") for name, value in sources.items()
                if isinstance(value, dict) and isinstance(value.get("index"), str)}
    prior = {name: value for name, value in existing.items()
             if name in _CUDA_PACKAGES and str(value).startswith("pytorch-cu")}
    changed = prior != {name: index_name for name in _CUDA_PACKAGES}
    for name in _CUDA_PACKAGES:
        sources[name] = index.copy()
    indexes = uv.setdefault("index", tomlkit.aot())
    for table in list(indexes.body):
        if isinstance(table, dict) and re.fullmatch(r"pytorch-cu\d+", str(table.get("name", ""))):
            indexes.remove(table)
    entry = tomlkit.table()
    entry.add("name", index_name)
    entry.add("url", f"{_PYTORCH_INDEX}/{build}")
    entry.add("explicit", True)
    indexes.append(entry)
    rendered = tomlkit.dumps(doc)
    if rendered != text:
        if not re.search(r"torch\s*[=<>!~]", rendered):
            raise CudaWheelRepairError(
                "The CUDA wheel source would apply but the project declares no torch dependency")
        pyproject.write_text(rendered)
    return {"index": index_name, "url": f"{_PYTORCH_INDEX}/{build}", "changed": rendered != text,
            "torch": f"{torch_version[0]}.{torch_version[1]}"}


def cuda_smoke(python: Path, timeout: float = 180) -> dict:
    code = (
        "import json, torch\n"
        "x = torch.randn(64, 64, device='cuda')\n"
        "y = float((x @ x).sum().item())\n"
        "print(json.dumps({'ok': y == y, 'device': torch.cuda.get_device_name(0),\n"
        " 'capability': list(torch.cuda.get_device_capability(0)),\n"
        " 'arch_list': list(torch.cuda.get_arch_list()),\n"
        " 'torch': torch.__version__, 'cuda': torch.version.cuda}))\n")
    result = _probe_json(python, code, timeout=timeout)
    if not result.get("ok"):
        raise CudaWheelRepairError(f"CUDA smoke check did not pass: {result}")
    return result


def repair_cuda_wheels(task, *, on_process=None, cancel=None) -> dict:
    """Repair a 'no kernel image' failure without consuming model repair rounds.

    Detects an installed torch build whose kernels do not cover the host GPUs,
    repoints the method-local UV project at the matching official PyTorch CUDA
    wheel index (same upstream torch version), resynchronizes and verifies with
    a real CUDA matmul. Raises CudaWheelRepairError when no official build can
    cover the device, so the caller can fall back to environment research.
    """
    project = task.method_dir / "environment"
    pyproject = project / "pyproject.toml"
    venv = project / ".venv"
    python = _venv_python(venv)
    if python is None:
        raise CudaWheelRepairError(f"Method environment has no interpreter at {venv}")
    state = torch_cuda_state(python)
    if state.get("error"):
        raise CudaWheelRepairError(f"Cannot inspect the installed torch: {state['error']}")
    capabilities = gpu_capabilities()
    if capabilities and all(wheel_supports(state.get("arch_list"), capability)
                            for capability in capabilities):
        raise CudaWheelRepairError(
            "Installed torch already covers every visible GPU; the kernel-image "
            "failure is not explained by the wheel build")
    build, torch_version = select_cuda_index(state, capabilities, fetch=_http_fetcher())
    source = apply_cuda_wheel_source(pyproject, build, torch_version)
    result = install(task, on_process=on_process, cancel=cancel,
                     recovery={"mode": "sync", "reason": "Re-resolve against the official "
                               f"PyTorch {build} wheels for sm_" +
                               ",".join(str(a * 10 + b) for a, b in capabilities)})
    smoke = cuda_smoke(python)
    return {"build": build, "source": source, "smoke": smoke, "install": result}



def plan_recovery(task, error, previous=None) -> dict:
    """Plan one repair without importing code or changing the method environment.

    Returns mode, packages (distribution names), missing_import (top level or
    None), and reason. Pass the previous plan, including any controller fields,
    to escalate any failed targeted repair to one full reinstall, then research.
    Error may be an exception, traceback, or JSON-serialized finding evidence.
    """
    missing = error.name if isinstance(error, ModuleNotFoundError) else None
    if not missing:
        matches = re.findall(r"No module named \\?[\"']([\w.]+)\\?[\"']", str(error))
        missing = matches[-1] if matches else None
    missing = missing.split(".")[0] if missing else None
    action = {"mode": "research", "packages": [], "missing_import": missing, "reason": ""}

    def choose(mode, reason, packages=None):
        return {**action, "mode": mode, "packages": packages or [], "reason": reason}

    previous_mode = (previous or {}).get("mode")
    if cuda_arch_mismatch(error):
        return choose("cuda_wheel", "Installed torch wheels have no kernels for this GPU; "
                      "repoint the method project at the matching official CUDA wheel line.")
    if "Failed to initialize cache" in str(error) and not previous_mode:
        return choose("sync", "Retry the existing environment after recreating the UV cache.")
    if previous_mode == "reinstall":
        return choose("reinstall_all", "An import/environment failure persisted after targeted repair; "
                      "reinstall all packages once, even if the missing import changed.")
    if previous_mode in {"reinstall_all", "rebuild"}:
        return choose("research", "An import/environment failure persisted after a full reinstall; "
                      "environment research is required instead of repeating it.")
    if not missing or not missing.isidentifier():
        return choose("research", "No concrete ModuleNotFoundError import was found in the evidence.")

    project = task.method_dir / "environment"
    try:
        data = tomllib.loads((project / "pyproject.toml").read_text())
        requirements = list(data.get("project", {}).get("dependencies", []))
        for group in data.get("project", {}).get("optional-dependencies", {}).values():
            requirements.extend(group)
        for group in data.get("dependency-groups", {}).values():
            requirements.extend(item for item in group if isinstance(item, str))
        requirements.extend(data.get("tool", {}).get("uv", {}).get("dev-dependencies", []))
        declared = {_distribution_name(match[0]) for requirement in requirements
                    if (match := re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement))}
        lock = project / "uv.lock"
        if lock.is_file():
            declared.update(_distribution_name(package["name"])
                            for package in tomllib.loads(lock.read_text()).get("package", []))
        declared.discard(_distribution_name(data.get("project", {}).get("name", "")))
    except (OSError, ValueError, KeyError, TypeError):
        return choose("reinstall_all", "Project/lock declarations could not be read reliably; "
                      "reinstall all packages without guessing a distribution.")

    owners = set()
    incomplete = False
    venv = project / ".venv"
    metadata_dirs = set()
    for pattern in ("lib/python*/site-packages/*.dist-info", "lib64/python*/site-packages/*.dist-info",
                    "Lib/site-packages/*.dist-info"):
        metadata_dirs.update(path.resolve() for path in venv.glob(pattern)
                             if path.is_dir() and path.resolve().is_relative_to(venv.resolve()))
    for directory in sorted(metadata_dirs):
        name = None
        try:
            with (directory / "METADATA").open(errors="replace") as stream:
                for line in stream:
                    if not line.strip():
                        break
                    if line.lower().startswith("name:"):
                        name = line.partition(":")[2].strip()
                        break
            if not name or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", name):
                incomplete = True
                continue
            name = _distribution_name(name)
            top_level = directory / "top_level.txt"
            record = directory / "RECORD"
            if top_level.is_file() and missing in top_level.read_text(errors="replace").split():
                owners.add(name)
            elif record.is_file():
                with record.open(errors="replace", newline="") as stream:
                    for row in csv.reader(stream):
                        first = row[0].split("/", 1)[0] if row else ""
                        if first in {missing, missing + ".py"} or (
                                first.split(".", 1)[0] == missing and first.endswith((".so", ".pyd"))):
                            owners.add(name)
                            break
            elif not top_level.is_file():
                incomplete = True
        except (OSError, csv.Error):
            incomplete = True
    if len(owners) == 1:
        name = next(iter(owners))
        if name in declared:
            return choose("reinstall", f"Installed metadata maps missing import {missing!r} to declared/locked "
                          f"distribution {name!r}; reinstall its package files.", [name])
        return choose("research", f"Installed metadata maps {missing!r} to undeclared distribution {name!r}; "
                      "research its dependency declaration.")
    if owners or incomplete or _distribution_name(missing) in declared:
        return choose("reinstall_all", f"The distribution for {missing!r} cannot be resolved unambiguously "
                      "from local metadata and declarations; reinstall all packages without guessing.")
    return choose("research", f"No declared/locked distribution or installed metadata supplies {missing!r}; "
                  "research the missing dependency.")


def _install_action(recovery) -> dict:
    if recovery is not None and not isinstance(recovery, dict):
        raise HarnessError("Environment recovery must be an action dict")
    recovery = recovery if recovery is not None else {"mode": "sync"}
    requested = recovery.get("mode")
    if not isinstance(requested, str) or requested not in {"sync", "research", "reinstall", "reinstall_all", "rebuild"}:
        raise HarnessError("Unknown environment recovery mode")
    packages = recovery.get("packages", [])
    if not isinstance(packages, list) or any(
            not isinstance(package, str) or not re.fullmatch(
                r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", package) for package in packages):
        raise HarnessError("Recovery packages must be distribution names, without versions or options")
    if (requested == "reinstall") != bool(packages):
        raise HarnessError("Only targeted reinstall requires a nonempty packages list")
    mode = "sync" if requested == "research" else "reinstall_all" if requested == "rebuild" else requested
    return {"mode": mode, "packages": sorted({_distribution_name(package) for package in packages}),
            "missing_import": recovery.get("missing_import"),
            "reason": recovery.get("reason", "Synchronize the method-local UV project."),
            "requested_mode": requested}


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def register(task) -> dict:
    project = task.method_dir / "environment"
    config = project / "pyproject.toml"
    if not config.is_file():
        raise HarnessError("RESEARCH must produce " + relative(config))
    data = tomllib.loads(config.read_text())
    if not data.get("project", {}).get("requires-python"):
        raise HarnessError("The method UV project must declare project.requires-python")
    if "dependencies" not in data.get("project", {}):
        raise HarnessError("The method UV project must declare project.dependencies")
    # Every method environment executes through the EasyTSAD controller. Keep
    # the lightweight framework imports available even when an environment
    # worker only listed the upstream package requirements.
    dependencies = [item for item in list(data["project"].get("dependencies") or [])
                    if _distribution_name(re.split(r"[<>=!~ ]", item, 1)[0]) != "easytsad"]
    required = ("matplotlib>=3.5,<3.8", "toml>=0.10.2")
    normalized = {_distribution_name(re.split(r"[<>=!~ ]", item, 1)[0]) for item in dependencies}
    missing = [item for item in required if _distribution_name(re.split(r"[<>=!~ ]", item, 1)[0]) not in normalized]
    if missing:
        doc = tomlkit.parse(config.read_text())
        project_table = doc["project"]
        project_table["dependencies"] = tomlkit.array(dependencies + missing)
        config.write_text(tomlkit.dumps(doc))
        data = tomllib.loads(config.read_text())
    registry = ROOT / "envs/registry.toml"
    name = "method_" + task.method
    with open(registry.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        doc = tomlkit.parse(registry.read_text())
        envs = doc.setdefault("envs", tomlkit.table(is_super_table=True))
        for env_name, spec in envs.items():
            if task.method in spec.get("methods", []) and env_name != name:
                # Explicitly move this one method, preserving every other environment assignment.
                spec["methods"] = [method for method in spec.get("methods", []) if method != task.method]
        envs[name] = {"project": relative(project), "python": data["project"]["requires-python"],
                      "description": f"Method-local UV environment for {task.method}", "methods": [task.method]}
        fd, temporary = tempfile.mkstemp(prefix=".registry-", dir=registry.parent)
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(tomlkit.dumps(doc))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, registry)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)
    return {"environment": name, "project": relative(project), "venv": relative(project) + "/.venv",
            "lock": relative(project / "uv.lock"), "python": data["project"]["requires-python"]}


def install(task, *, on_process=None, cancel=None, recovery=None) -> dict:
    """Run one UV action under the controller's method/environment write lease.

    Research means normal sync after the environment worker. Rebuild is accepted
    as an alias for reinstall_all: no virtual environment directory is deleted.
    Success records UV completion only; the controller reruns the original import.
    """
    action = _install_action(recovery)
    project = task.method_dir / "environment"
    if project.is_symlink():
        raise HarnessError("Environment installation requires a method-local project")
    cfg = load()
    venv = project / ".venv"
    external_root = cfg.raw.get("paths", {}).get("method_env_root")
    legacy_venv = venv.is_symlink() and (
        not venv.exists() or not venv.resolve().is_relative_to(ROOT.resolve()))
    if legacy_venv and not external_root:
        external_root = "runtime/method-envs"
    target = None
    if external_root:
        external_root = (ROOT / Path(external_root).expanduser()).resolve()
        target = external_root / ("method_" + task.method)
        if target.is_symlink():
            raise HarnessError("Configured method environment must not be a symlink")
    if legacy_venv:
        if target is None or not target.is_relative_to(ROOT.resolve()):
            raise HarnessError("Legacy method environment migration requires repository-local storage")
        try:
            venv.unlink()
        except OSError as error:
            raise EnvironmentStorageError(f"Cannot unlink legacy method environment: {error}") from error
    elif venv.is_symlink() and (target is None or venv.resolve() != target):
        raise HarnessError("Method .venv must not be a symlink outside its configured storage path")
    result = register(task)
    result["action"] = action
    project = ROOT / result["project"]
    logs = task.method_dir / "reproduction"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / "environment-install.log"
    from .config import isolated_subprocess_env, uv_subprocess_env
    env = uv_subprocess_env(isolated_subprocess_env(cfg.network_env()), cfg.raw.get("uv", {}))
    cache = Path(env.get("UV_CACHE_DIR") or cfg.raw.get("paths", {}).get("uv_cache_dir", "runtime/uv-cache")).expanduser()
    if not cache.is_absolute():
        cache = ROOT / cache
    # A local cache behind a workspace symlink can disappear after a reboot.
    cache = cache.resolve()
    try:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as error:
        raise EnvironmentStorageError(f"Cannot create UV cache {cache}: {error}") from error
    if target and (venv.is_symlink() or not venv.exists()):
        try:
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not venv.is_symlink():
                venv.symlink_to(target, target_is_directory=True)
        except OSError as error:
            raise EnvironmentStorageError(f"Cannot prepare method environment {target}: {error}") from error
        venv = target
    env.update(UV_PROJECT_ENVIRONMENT=str(venv), UV_PYTHON_INSTALL_DIR=str(ROOT / "runtime/python"),
               UV_CACHE_DIR=str(cache), UV_MANAGED_PYTHON="1")
    argv = ["uv", "sync", "--project", str(project)]
    if action["mode"] == "reinstall_all":
        argv.append("--reinstall")
    for package in action["packages"]:
        argv.extend(["--reinstall-package", package])
    metadata_path = logs / "environment-install.json"
    metadata_path.unlink(missing_ok=True)
    with open(log_path, "a+", errors="replace") as output:
        output.write("Environment install action: " + json.dumps(action, ensure_ascii=False) + "\n")
        output.flush()
        delays = (2, 5, 10)
        for attempt in range(len(delays) + 1):
            log_offset = output.tell()
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
            from .scheduler import process_identity
            record = {"id": "environment:" + str(process.pid), "kind": "environment", "pid": process.pid,
                      "processIdentity": process_identity(process.pid), "argv": argv, "cwd": ".",
                      "log": relative(log_path), "startedAt": now(), "status": "running", "action": action}
            try:
                if on_process:
                    on_process(record)
                while process.poll() is None:
                    cancelled = cancel.is_set() if hasattr(cancel, "is_set") else cancel() if callable(cancel) else False
                    if cancelled:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            with contextlib.suppress(ProcessLookupError):
                                os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        raise HarnessError("Environment installation cancelled")
                    time.sleep(.25)
                if process.returncode:
                    output.seek(log_offset)
                    failure = f"UV installation failed ({process.returncode}): {output.read()[-4000:]}"
                    if "disk quota exceeded" in failure.lower() or "no space left on device" in failure.lower():
                        raise EnvironmentStorageError(failure)
                    transient = any(term in failure.lower() for term in (
                        "tls", "handshake", "eof", "connection reset", "timed out", "timeout",
                        "reqwest", "stream error"))
                    if not transient:
                        raise EnvironmentInstallError(failure)
                    if attempt == len(delays):
                        raise EnvironmentNetworkError(failure)
                    retry_delay = delays[attempt]
                    output.write(f"\nTransient uv network failure; retrying in {retry_delay}s\n")
                    output.flush()
            finally:
                if process.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                if on_process:
                    on_process({**record, "status": "finished", "returncode": process.returncode, "finishedAt": now()})
            if process.returncode == 0:
                break
            deadline = time.monotonic() + retry_delay
            while time.monotonic() < deadline:
                cancelled = cancel.is_set() if hasattr(cancel, "is_set") else cancel() if callable(cancel) else False
                if cancelled:
                    raise HarnessError("Environment installation cancelled")
                time.sleep(min(.25, max(0, deadline - time.monotonic())))
    if not (project / "uv.lock").is_file():
        raise HarnessError("UV succeeded without producing the method uv.lock")
    # Make vendored upstream modules importable from every normal entry point.
    python = _venv_python(venv)
    injected = []
    if python is not None:
        try:
            site = subprocess.check_output([str(python), "-c", "import site; print(site.getsitepackages()[0])"],
                                           text=True, cwd=ROOT, env=load().network_env()).strip()
            method_dir = task.method_dir
            paths = [method_dir / "upstream", method_dir / "upstream/src"]
            injected = [str(path.resolve()) for path in paths if path.is_dir()]
            if injected:
                pth = Path(site) / "easytsad_method_upstream.pth"
                pth.write_text("\n".join(injected) + "\n")
        except (OSError, subprocess.SubprocessError, IndexError):
            injected = []
    result["upstream_paths"] = injected
    if python is not None:
        smoke_code = ("import EasyTSAD.Controller; import importlib; "
                      f"importlib.import_module('EasyTSAD.Methods.{task.method}.{task.method}')")
        smoke = subprocess.run([str(python), "-c", smoke_code], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=180)
        result["smoke"] = {"ok": smoke.returncode == 0, "stdout": smoke.stdout[-2000:],
                           "stderr": smoke.stderr[-4000:]}
        if smoke.returncode:
            raise EnvironmentInstallError("Environment install completed but the real framework/method "
                                          f"import smoke test failed:\n{smoke.stderr[-3000:]}")
    fd, temporary = tempfile.mkstemp(prefix=".environment-install-", dir=logs)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, metadata_path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
    return result
