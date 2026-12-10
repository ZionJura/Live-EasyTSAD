import hashlib
import json
import os
import shutil
import tarfile
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tsad_harness import bundle, cli

METHOD = "BundleFixture"
LEGACY_RUN = Path("LiveLeaderBoard/results/runs") / METHOD / "naive/NAB/reference"


@pytest.fixture
def roots(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "target"
    for root in (source, target):
        (root / "envs").mkdir(parents=True)
        (root / "envs/registry.toml").write_text('[envs.torch2]\nmethods = ["Other"]\n')
    method = source / "EasyTSAD/Methods" / METHOD
    (method / "environment/.venv").mkdir(parents=True)
    (method / "environment/.venv/example.py").write_text("unexpected\n")
    (method / "environment/pyproject.toml").write_text(
        '[project]\nname = "fixture"\nrequires-python = ">=3.11"\ndependencies = []\n'
    )
    (method / "environment/uv.lock").write_text("version = 1\n")
    (method / "__init__.py").write_text("from .BundleFixture import BundleFixture\n")
    (method / f"{METHOD}.py").write_text("class BundleFixture: pass\n")
    (method / "model.ckpt").write_bytes(b"dummy")

    def select(root):
        monkeypatch.setattr(bundle, "ROOT", root)
        monkeypatch.setattr(bundle, "load", lambda: SimpleNamespace(
            methods_dir=root / "EasyTSAD/Methods", tasks_dir=root / "EasyTSAD/Harness/tasks", raw={}))
    monkeypatch.delenv("TSAD_HARNESS_RUNTIME", raising=False)
    monkeypatch.setattr(bundle.subprocess, "run", _mock_git(bundle.subprocess.run))
    select(source)
    return source, target, select


def _mock_git(run):
    def dispatch(command, *args, **kwargs):
        if command[:2] == ["git", "rev-parse"]:
            return SimpleNamespace(stdout="a" * 40 + "\n")
        return run(command, *args, **kwargs)
    return dispatch


def add_legacy(root, *, packed=False):
    run = root / LEGACY_RUN
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({
        "run_id": "reference", "method": METHOD, "schema": "naive", "dataset": "NAB",
        "status": "success", "finished_at": "2025-01-01T00:00:00+00:00",
    }))
    (run / "metrics.json").write_text(json.dumps({
        "summary": {"EventF1": {"f1": 0.5}}, "per_curve": {"curve": {"EventF1": {"f1": 0.5}}},
    }))
    score = np.array([.3, .25, .75])
    if packed:
        np.savez_compressed(run / "scores.npz", curve=score)
    else:
        (run / "scores").mkdir()
        np.save(run / "scores/curve.npy", score)
    return score


@pytest.mark.parametrize("extension,packed", [("", False), (".tar.gz", True), (".tar.zst", False)])
def test_export_import_round_trip(roots, tmp_path, extension, packed):
    if extension == ".tar.zst" and shutil.which("zstd") is None:
        pytest.skip("zstd executable is unavailable")
    source, target, select = roots
    scores = add_legacy(source, packed=packed)
    out = tmp_path / ("artifact" + extension)
    bundle.export_bundle(METHOD, out, all_done=True)
    with bundle.tempfile.TemporaryDirectory() as temp:
        extracted = bundle._extract(out, Path(temp))
        payload = "\n".join(p.read_text() for p in extracted.rglob("*") if p.is_file() and p.suffix != ".npz")
        for private in ("_".join(("source", "host")), bundle.socket.gethostname(), str(source), str(target)):
            assert private not in payload
        assert (extracted / "env/uv.lock").is_file()
        assert not list(extracted.rglob(".venv"))
        assert not list(extracted.rglob("*.ckpt"))
    if extension == ".tar.gz":
        with tarfile.open(out) as archive:
            assert all(m.uid == m.gid == 0 and not m.uname and not m.gname for m in archive)

    select(target)
    original = sorted(target.rglob("*"))
    preview = bundle.import_bundle(out, dry_run=True, verify=True)
    assert preview["verification"] == {"NAB": "passed"}
    assert sorted(target.rglob("*")) == original
    imported = bundle.import_bundle(out, verify=True)
    assert imported["status"] == "done"
    run, = (target / LEGACY_RUN.parent).iterdir()
    np.testing.assert_array_equal(np.load(run / "scores.npz", allow_pickle=False)["curve"], scores)
    state = target / "EasyTSAD/Harness/tasks" / METHOD / "state.json"
    output = "\n".join(p.read_text() for p in (state, run / "manifest.json", run / "metrics.json"))
    assert json.loads(state.read_text())["imported"] is True
    for private in ("_".join(("source", "host")), bundle.socket.gethostname(), str(source), str(target)):
        assert private not in output
    assert bundle.import_bundle(out)["action"] == "unchanged"
    store = bundle.Store(target / "runtime/harness-workbench/state.sqlite3")
    try:
        job = store.get("jobs", METHOD)
        assert job["imported"] is True and job["status"] == "done" and job["version"] == 1
        assert all(private not in json.dumps(job) for private in
                   ("_".join(("source", "host")), bundle.socket.gethostname(), str(source), str(target)))
    finally:
        store.close()
    registry = tomllib.loads((target / "envs/registry.toml").read_text())["envs"]
    assert registry[f"method_{METHOD}"]["methods"] == [METHOD]
    assert registry["torch2"]["methods"] == ["Other"]


def test_native_results_are_retained(roots, tmp_path):
    source, target, select = roots
    identity = Path(METHOD, "naive", "NAB")
    run = source / "EasyTSAD/Methods" / METHOD / "reproduction/runs/reference/naive/NAB"
    run.mkdir(parents=True)
    scores = source / "Results/Scores" / identity
    scores.mkdir(parents=True)
    np.save(scores / "curve.npy", np.array([0.5, 0.4]))
    metrics = Path("Results/Evals") / identity
    (source / metrics).mkdir(parents=True)
    fields = {}
    digests = {}
    for key, name, data in (("all_path", "all.json", {"curve": {"F1": 0.5}}),
                            ("avg_path", "avg.json", {"F1": 0.5})):
        path = metrics / name
        fields[key] = path.as_posix()
        (source / path).write_text(json.dumps(data))
        digests[key] = hashlib.sha256((source / path).read_bytes()).hexdigest()
    (run / "manifest.json").write_text(json.dumps({
        "method": METHOD, "schema": "naive", "dataset": "NAB", "status": "success",
        "result_format": "easytsad-v1", "canonical_metrics_committed": True,
        "result_sha256": digests, **fields,
    }))
    out = bundle.export_bundle(METHOD, tmp_path / "offline")
    select(target)
    assert bundle.import_bundle(out, dry_run=True, verify=True)["verification"] == {"NAB": "passed"}


def test_conflict_policies(roots, tmp_path):
    _, target, select = roots
    out = bundle.export_bundle(METHOD, tmp_path / "out")
    select(target)
    local = target / "EasyTSAD/Methods" / METHOD / f"{METHOD}.py"
    local.parent.mkdir(parents=True)
    local.write_text("local = True\n")
    timestamp = bundle.datetime.fromisoformat(json.loads((out / "manifest.json").read_text())["exported_at"]).timestamp()
    os.utime(local, (timestamp + 60, timestamp + 60))
    assert bundle.import_bundle(out, conflict="keep-local")["action"] == "kept_local"
    assert bundle.import_bundle(out, conflict="keep-newer")["action"] == "kept_local"
    os.utime(local, (timestamp - 60, timestamp - 60))
    assert bundle.import_bundle(out, conflict="keep-newer", dry_run=True)["action"] == "import"
    assert local.read_text() == "local = True\n"
    assert bundle.import_bundle(out, conflict="replace")["action"] == "import"
    assert "class BundleFixture" in local.read_text()


def test_corruption_and_private_values(roots, tmp_path):
    source, target, select = roots
    out = bundle.export_bundle(METHOD, tmp_path / "out")
    (out / "code/EasyTSAD/Methods" / METHOD / f"{METHOD}.py").write_text("tampered\n")
    select(target)
    with pytest.raises(bundle.HarnessError, match="checksum"):
        bundle.import_bundle(out)
    for value in (bundle.socket.gethostname(), str(source), bundle.getpass.getuser(), "_".join(("source", "host"))):
        with pytest.raises(bundle.HarnessError):
            bundle._safe_text(value)


def test_cli(roots, tmp_path, capsys):
    _, target, select = roots
    out = tmp_path / "out"
    assert cli.main(["bundle", "export", METHOD, "--out", str(out)]) == 0
    select(target)
    assert cli.main(["bundle", "import", str(out), "--dry-run"]) == 0
    assert "\"dry_run\": true" in capsys.readouterr().out
