"""EasyTSAD environment manager (invoked through `scripts/tsad`).

Reads envs/registry.toml and drives uv so that every method runs inside the
environment it is registered to. Stdlib only; requires Python >= 3.11.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(os.environ.get("TSAD_ROOT", Path(__file__).resolve().parent.parent))
ENVS_DIR = ROOT / "envs"
REGISTRY = ENVS_DIR / "registry.toml"
DOC = ENVS_DIR / "ENVIRONMENTS.md"
METHODS_DIR = ROOT / "EasyTSAD" / "Methods"

ENV_TEMPLATE = """\
# Environment: {name}
# {description}

[project]
name = "tsad-env-{name}"
version = "0.0.0"
requires-python = "=={python}.*"
dependencies = [
    "easytsad",
    # add the method-specific dependencies here
]

[tool.uv]
package = false

[tool.uv.sources]
easytsad = {{ path = "../..", editable = true }}
"""


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def load_registry() -> dict:
    with open(REGISTRY, "rb") as f:
        reg = tomllib.load(f)
    reg.setdefault("envs", {})
    reg.setdefault("notes", {})
    seen: dict[str, str] = {}
    for env, spec in reg["envs"].items():
        if not env_project(env, spec=spec).joinpath("pyproject.toml").exists():
            die(f"env '{env}' is registered but envs/{env}/pyproject.toml is missing")
        for m in spec.get("methods", []):
            if m in seen:
                die(f"method '{m}' is registered in both '{seen[m]}' and '{env}'")
            seen[m] = env
    reg["method_env"] = seen
    return reg


def env_project(env: str, *, spec: dict | None = None) -> Path:
    if spec is None:
        with open(REGISTRY, "rb") as stream:
            spec = tomllib.load(stream).get("envs", {}).get(env, {})
    project = ROOT / spec["project"] if spec.get("project") else ENVS_DIR / env
    project = project.resolve()
    if ROOT.resolve() not in project.parents:
        die("environment project must be inside the repository")
    return project


def env_venv(env: str) -> Path:
    project = env_project(env)
    return project / (".venv" if project.parent.parent == METHODS_DIR.resolve() else "venv")


def env_vars(env: str) -> dict:
    e = dict(os.environ)
    e["UV_PROJECT_ENVIRONMENT"] = str(env_venv(env))
    return e


def uv(env: str, *args: str, check: bool = True) -> int:
    cmd = ["uv", *args, "--project", str(env_project(env))]
    print("+ " + " ".join(cmd), file=sys.stderr)
    rc = subprocess.call(cmd, env=env_vars(env), cwd=ROOT)
    if check and rc != 0:
        die(f"uv failed for env '{env}' (exit {rc})")
    return rc


def uv_run(env: str, command: list[str]) -> None:
    """Run `command` inside env, with the repository root as cwd."""
    if not command:
        die("missing command after '--'")
    cmd = ["uv", "run", "--project", str(env_project(env)), "--", *command]
    os.chdir(ROOT)
    os.execvpe(cmd[0], cmd, env_vars(env))


def select_envs(reg: dict, names: list[str]) -> list[str]:
    for n in names:
        if n not in reg["envs"]:
            die(f"unknown env '{n}'. Known: {', '.join(reg['envs'])}")
    return names or list(reg["envs"])


def method_dirs() -> list[str]:
    return sorted(p.name for p in METHODS_DIR.iterdir()
                  if p.is_dir() and not p.name.startswith(("_", ".")))


# ---------------------------------------------------------------- commands
def cmd_sync(reg, a):
    for env in select_envs(reg, a.envs):
        uv(env, "sync", *(["--locked"] if a.locked else []))


def cmd_lock(reg, a):
    for env in select_envs(reg, a.envs):
        uv(env, "lock", *(["--upgrade"] if a.upgrade else []))


def cmd_add(reg, a):
    select_envs(reg, [a.env])
    uv(a.env, "add", *a.packages)


def cmd_run(reg, a):
    env = reg["method_env"].get(a.method)
    if env is None:
        die(f"method '{a.method}' is not registered in envs/registry.toml")
    uv_run(env, a.command)


def cmd_env(reg, a):
    select_envs(reg, [a.env])
    uv_run(a.env, a.command)


def cmd_which(reg, a):
    env = reg["method_env"].get(a.method)
    if env is None:
        die(f"method '{a.method}' is not registered")
    print(env)


def cmd_list(reg, a):
    for env, spec in reg["envs"].items():
        venv = env_venv(env)
        state = "synced" if venv.exists() else "not synced"
        print(f"{env:<12} python {spec.get('python', '?'):<6} [{state}]  {spec.get('description', '')}")
        print("    " + ", ".join(spec.get("methods", [])))
    unregistered = [m for m in method_dirs()
                    if m not in reg["method_env"] and m not in reg["notes"]]
    if unregistered:
        print("\nUnregistered method folders: " + ", ".join(unregistered))


def cmd_check(reg, a):
    """Import every registered method inside its environment."""
    failed = []
    for env in select_envs(reg, a.envs):
        methods = reg["envs"][env].get("methods", [])
        if not methods:
            continue
        code = (
            "import sys, traceback\n"
            "import EasyTSAD.Controller  # must precede EasyTSAD.Methods (circular import)\n"
            f"for m in {methods!r}:\n"
            "    try:\n"
            "        __import__('EasyTSAD.Methods.' + m + '.' + m)\n"
            "        print('  ok    ', m)\n"
            "    except Exception as e:\n"
            "        print('  FAIL  ', m, '->', type(e).__name__ + ':', str(e).splitlines()[0] if str(e) else '')\n"
        )
        print(f"[{env}]")
        out = subprocess.run(
            ["uv", "run", "--project", str(env_project(env)), "--", "python", "-c", code],
            env=env_vars(env), cwd=ROOT, capture_output=True, text=True,
        )
        sys.stdout.write(out.stdout)
        if out.returncode != 0:
            sys.stdout.write(out.stderr)
            failed.append(env)
        failed += [f"{env}:{l.split()[1]}" for l in out.stdout.splitlines() if l.strip().startswith("FAIL")]
    if failed:
        print("\nfailures: " + ", ".join(failed))
        sys.exit(1)


def cmd_new(reg, a):
    d = ENVS_DIR / a.name
    if d.exists():
        die(f"envs/{a.name} already exists")
    d.mkdir(parents=True)
    desc = a.description or f"Environment for {', '.join(a.methods) or 'new methods'}."
    (d / "pyproject.toml").write_text(ENV_TEMPLATE.format(name=a.name, python=a.python, description=desc))
    for m in a.methods:
        if m in reg["method_env"]:
            print(f"warning: '{m}' is still registered in '{reg['method_env'][m]}'; "
                  f"remove it there by hand", file=sys.stderr)
    with open(REGISTRY, "a") as f:
        f.write(f'\n[envs.{a.name}]\npython = "{a.python}"\ndescription = "{desc}"\n'
                f"methods = [{', '.join(repr(m).replace(chr(39), chr(34)) for m in a.methods)}]\n")
    print(f"created envs/{a.name}/pyproject.toml and registered it in envs/registry.toml")
    print(f"next: scripts/tsad add {a.name} <packages...> && scripts/tsad check {a.name}")


def cmd_remove(reg, a):
    select_envs(reg, [a.env])
    venv = ENVS_DIR / a.env / "venv"
    if venv.exists():
        shutil.rmtree(venv)
        print(f"removed {venv.relative_to(ROOT)} (definition and lock file kept)")


def experiment_gpus(requested, recovering: bool):
    """Resolve launcher slots to CUDA UUIDs when a site allowlist is configured."""
    if requested:
        slots = [gpu.strip() for gpu in requested.split(",")]
    else:
        slots = [None]
    config = Path(os.environ.get("TSAD_HARNESS_CONFIG", ROOT / "EasyTSAD/Harness/config.toml"))
    if not config.exists():
        return slots, False
    with config.open("rb") as stream:
        allowlist = tomllib.load(stream).get("interactive", {}).get("allowed_gpu_uuids")
    if allowlist is None:
        return slots, False
    if not isinstance(allowlist, list) or any(
            not isinstance(gpu, str) or not gpu.startswith("GPU-") for gpu in allowlist):
        die("interactive.allowed_gpu_uuids must be a list of GPU UUIDs")
    if recovering:
        return [""], False
    try:
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        die(f"Cannot validate experiment GPU selection: {error}")
    devices = [tuple(field.strip() for field in row.split(",", 1))
               for row in inventory.splitlines() if "," in row]
    if not requested:
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        slots = mask.split(",") if mask is not None else list(allowlist)
    resolved = []
    for token in slots:
        token = token.strip()
        matches = [uuid for index, uuid in devices if token == index or
                   (token.startswith("GPU-") and uuid.startswith(token))]
        if len(matches) != 1 or matches[0] not in allowlist:
            if requested:
                die(f"GPU selector {token!r} is outside interactive.allowed_gpu_uuids")
            continue
        if matches[0] not in resolved:
            resolved.append(matches[0])
    if not resolved:
        die("No allowed CUDA device selected for model execution")
    return resolved, True


def cmd_exp(reg, a):
    """Run an experiment spec. The unit of work is one (method, dataset) pair, run
    in the method's env and pinned to one GPU slot; pairs are spread over all
    slots. Results go to the original EasyTSAD Results directory."""
    import datetime as dt
    import signal
    import time

    spec_path = Path(a.spec).resolve()
    with open(spec_path, "rb") as f:
        spec = tomllib.load(f)
    methods = a.methods or spec.get("methods", [])
    datasets = a.datasets or spec.get("datasets", [])
    if not methods:
        die("no methods given (spec 'methods' or --methods)")
    missing = [m for m in methods if m not in reg["method_env"]]
    if missing:
        die(f"methods not registered in envs/registry.toml: {', '.join(missing)}")
    slots, require_cuda = experiment_gpus(a.gpus, spec.get("recover_publication") is True)
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = spec.get("name", spec_path.stem)
    logs = ROOT / "LiveLeaderBoard" / "results" / "logs" / f"{run_id}_{name}"
    logs.mkdir(parents=True, exist_ok=True)
    slots = slots * max(1, a.per_gpu)
    # Datasets in spec order, methods interleaved, so every method makes progress early.
    # Separate Harness jobs have separate launchers. Bound their default
    # native thread pools even when this launcher only sees one experiment.
    # This also avoids exceeding the compiled thread limit of OpenBLAS.
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    threads = min(8, max(1, cpu_count // (len(slots) * max(1, a.concurrent_exps))))
    queue = [(m, d) for d in datasets for m in methods]
    running: dict[int, tuple[subprocess.Popen, str, str, Path]] = {}  # slot index -> job
    failed = []
    stop_requested = False
    print(f"experiment '{name}' run_id={run_id} jobs={len(queue)} slots={slots}", flush=True)

    def stop(signum, frame):
        nonlocal stop_requested
        # A signal can interrupt poll() while it holds a subprocess wait lock.
        # Defer signaling and waiting to the main loop.
        stop_requested = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    while queue or running:
        if stop_requested:
            for p, *_ in running.values():
                p.send_signal(signal.SIGTERM)
            for p, *_ in running.values():
                p.wait()
            print("interrupted; running jobs were marked 'aborted'", flush=True)
            sys.exit(130)
        for i, gpu in enumerate(slots):
            if i in running or not queue:
                continue
            m, d = queue.pop(0)
            env = reg["method_env"][m]
            e = env_vars(env)
            e["PYTHONPATH"] = str(ROOT) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
            if e.get("TSAD_ATTEMPT_ID"):
                # A Harness attempt already owns and installed this environment.
                e["UV_NO_SYNC"] = "1"
            e["TSAD_ENV"] = env
            e.setdefault("TQDM_DISABLE", "1")  # progress bars would bloat the logs
            # Share the CPU cores between concurrent jobs instead of oversubscribing them.
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                e.setdefault(var, str(threads))
            if gpu is not None:
                e["CUDA_VISIBLE_DEVICES"] = gpu
            if require_cuda:
                e["TSAD_REQUIRE_CUDA"] = "1"
            out = logs / f"{m}_{d}.out"
            cmd = ["uv", "run", "--project", str(env_project(env)), "--", "python",
                   str(ROOT / "LiveLeaderBoard" / "pipeline" / "run.py"),
                   "--spec", str(spec_path), "--method", m, "--run-id", run_id,
                   "--datasets", d, *(["--force"] if a.force else [])]
            fh = open(out, "w")
            running[i] = (subprocess.Popen(cmd, env=e, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT), m, d, out)
            print(f"  start  {m:<14} {d:<8} env={env:<8} gpu={gpu}", flush=True)
        time.sleep(2)
        for i, (p, m, d, out) in list(running.items()):
            if p.poll() is None:
                continue
            del running[i]
            if p.returncode != 0:
                failed.append(f"{m}/{d}")
            res = [l for l in out.read_text(errors="replace").splitlines()
                   if l.startswith(("[success]", "[failed]", "[skip]", "[aborted]"))]
            print(f"  {'done' if p.returncode == 0 else 'FAILED':<6} {m:<14} {d:<8} "
                  f"{res[-1].split(' ')[0] if res else f'(exit {p.returncode})'}  "
                  f"[{len(queue)} queued, {len(running)} running]", flush=True)
            try:
                cmd_export(reg, a)  # keep leaderboard files current while the experiment runs
            except Exception as ex:  # never let export problems kill the scheduler
                print(f"  export failed: {ex}", flush=True)
    cmd_export(reg, a)
    if failed:
        print("failed: " + ", ".join(failed) + " (see manifest.json 'error' in their run dirs)")
        sys.exit(1)


def _lb_export():
    sys.path.insert(0, str(ROOT / "LiveLeaderBoard" / "pipeline"))
    import export  # noqa: E402
    return export


def cmd_export(reg, a):
    lb, bm = _lb_export().export()
    print(f"wrote {lb.relative_to(ROOT)} and {bm.relative_to(ROOT)}")


def cmd_table(reg, a):
    ex = _lb_export()
    ex.export()
    print(ex.table(a.schema, a.metric))


def cmd_status(reg, a):
    """Show runs that are still in progress, with curve-level progress."""
    runs = ROOT / "LiveLeaderBoard" / "results" / "runs"
    found = False
    for man_path in sorted(runs.glob("*/*/*/*/manifest.json")):
        import json
        man = json.loads(man_path.read_text())
        if man.get("status") != "running":
            continue
        found = True
        d = man_path.parent
        total = len(man["config"].get("curves") or
                    [p for p in (ROOT / "datasets" / man["dataset_type"] / man["dataset"]).iterdir() if p.is_dir()])
        done = len(list((d / "scores").glob("*.npy")))
        print(f"{man['method']:<14} {man['schema']:<10} {man['dataset']:<8} {done:>4}/{total:<4} "
              f"started {man['started_at']}  ({d.relative_to(ROOT)})")
    if not found:
        print("no runs in progress")


def cmd_doc(reg, a):
    lines = [
        "# Environments",
        "",
        "<!-- Generated by `scripts/tsad doc` from envs/registry.toml. Do not edit by hand. -->",
        "",
        "| Environment | Python | Description | Methods |",
        "| --- | --- | --- | --- |",
    ]
    for env, spec in reg["envs"].items():
        lines.append(f"| `{env}` | {spec.get('python', '?')} | {spec.get('description', '')} | "
                     f"{', '.join(spec.get('methods', []))} |")
    lines += ["", "## Method lookup", "", "| Method | Environment | Notes |", "| --- | --- | --- |"]
    names = sorted(set(reg["method_env"]) | set(reg["notes"]), key=str.lower)
    for m in names:
        env = reg["method_env"].get(m)
        lines.append(f"| {m} | {f'`{env}`' if env else '-'} | {reg['notes'].get(m, '')} |")
    unregistered = [m for m in method_dirs() if m not in names]
    if unregistered:
        lines += ["", "Unregistered method folders: " + ", ".join(unregistered)]
    DOC.write_text("\n".join(lines) + "\n")
    print(f"wrote {DOC.relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser(prog="scripts/tsad", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sync", help="create/update env venvs from their lock files")
    s.add_argument("envs", nargs="*"); s.add_argument("--locked", action="store_true",
                                                      help="fail if uv.lock is out of date")
    s.set_defaults(fn=cmd_sync)
    s = sub.add_parser("lock", help="(re)resolve env lock files")
    s.add_argument("envs", nargs="*"); s.add_argument("--upgrade", action="store_true")
    s.set_defaults(fn=cmd_lock)
    s = sub.add_parser("add", help="add dependencies to an env (updates pyproject + lock + venv)")
    s.add_argument("env"); s.add_argument("packages", nargs="+"); s.set_defaults(fn=cmd_add)
    s = sub.add_parser("run", help="run a command in the env registered for METHOD")
    s.add_argument("method"); s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("env", help="run a command in a named env")
    s.add_argument("env"); s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_env)
    s = sub.add_parser("which", help="print the env a method is registered to")
    s.add_argument("method"); s.set_defaults(fn=cmd_which)
    s = sub.add_parser("list", help="list envs, their methods and sync state")
    s.set_defaults(fn=cmd_list)
    s = sub.add_parser("check", help="import every registered method inside its env")
    s.add_argument("envs", nargs="*"); s.set_defaults(fn=cmd_check)
    s = sub.add_parser("new", help="scaffold and register a new env")
    s.add_argument("name"); s.add_argument("--python", required=True)
    s.add_argument("--methods", nargs="*", default=[]); s.add_argument("--description")
    s.set_defaults(fn=cmd_new)
    s = sub.add_parser("remove", help="delete an env's venv (keeps its definition)")
    s.add_argument("env"); s.set_defaults(fn=cmd_remove)
    s = sub.add_parser("doc", help="regenerate envs/ENVIRONMENTS.md")
    s.set_defaults(fn=cmd_doc)
    s = sub.add_parser("exp", help="run an experiment spec into original EasyTSAD Results")
    s.add_argument("spec"); s.add_argument("--methods", nargs="*")
    s.add_argument("--datasets", nargs="*", help="subset of the spec's datasets")
    s.add_argument("--gpus", help="comma-separated GPU ids, one method process per slot, e.g. 0,1,2")
    s.add_argument("--per-gpu", type=int, default=1, help="concurrent jobs per GPU (default 1)")
    s.add_argument("--concurrent-exps", type=int, default=1,
                   help="number of experiments running side by side, used to split CPU threads (default 1)")
    s.add_argument("--force", action="store_true", help="re-run even if an identical successful run exists")
    s.set_defaults(fn=cmd_exp)
    s = sub.add_parser("export", help="rebuild results/leaderboard.json and results/benchmark.json")
    s.set_defaults(fn=cmd_export)
    s = sub.add_parser("status", help="show in-progress runs and their curve progress")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("table", help="print the current leaderboard as a text table")
    s.add_argument("--schema"); s.add_argument("--metric", default="event_f1")
    s.set_defaults(fn=cmd_table)

    a = p.parse_args()
    if getattr(a, "command", None) and a.command[:1] == ["--"]:
        a.command = a.command[1:]
    a.fn(load_registry(), a)


if __name__ == "__main__":
    main()
