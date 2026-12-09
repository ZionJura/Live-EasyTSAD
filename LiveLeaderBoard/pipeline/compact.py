"""Losslessly consolidate loose score files in completed legacy runs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def _digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.digest()


def _pack(archive: Path, files: list[Path]) -> None:
    digests = {}
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=3) as output:
        for path in files:
            digest = hashlib.sha256()
            with path.open("rb") as source, output.open(path.name, "w", force_zip64=True) as member:
                for chunk in iter(lambda: source.read(1 << 20), b""):
                    digest.update(chunk)
                    member.write(chunk)
            digests[path.name] = digest.digest()
    with ZipFile(archive) as bundle:
        for name, expected in digests.items():
            with bundle.open(name) as member:
                if _digest(member) != expected:
                    raise ValueError(f"Score differs from archive: {archive}/{name}")


def compact_run(directory: Path) -> tuple[int, int]:
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest.get("status") != "success" or manifest.get("partial")
            or (manifest.get("config") or {}).get("curves")
            or manifest.get("result_format") == "easytsad-v1"):
        return 0, 0
    if not (directory / "metrics.json").is_file():
        return 0, 0
    scores = directory / "scores"
    if scores.is_symlink() or not scores.is_dir():
        return 0, 0
    with os.scandir(scores) as entries:
        files = sorted(Path(entry.path) for entry in entries
                       if entry.name.endswith(".npy") and entry.is_file(follow_symlinks=False))
    if not files:
        return 0, 0
    archive = directory / "scores.npz"
    if archive.is_symlink():
        raise ValueError(f"Unexpected archive symlink: {archive}")
    original = sum(p.stat().st_size for p in files)
    existing = archive.exists()
    if not existing:
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            candidate = Path(staging) / archive.name
            _pack(candidate, files)
            if candidate.stat().st_size >= original:
                return 0, 0
            with candidate.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(candidate, archive)
            fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    else:
        _verify(archive, files)
    for path in files:
        path.unlink()
    return len(files), original - (0 if existing else archive.stat().st_size)


def _verify(archive: Path, files) -> None:
    with ZipFile(archive) as bundle:
        for path in files:
            with bundle.open(path.name) as member, path.open("rb") as original:
                if _digest(member) != _digest(original):
                    raise ValueError(f"Score differs from archive: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--workers", type=int, default=1, help="number of distinct runs to archive at once")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    count = saved = failures = 0
    manifests = sorted((args.root / "LiveLeaderBoard/results/runs").glob("*/*/*/*/manifest.json"))

    def compact(manifest):
        try:
            files, size = compact_run(manifest.parent)
            if files:
                print(f"{manifest.parent.relative_to(args.root)}: {files} arrays, {size} bytes saved", flush=True)
            return files, size, 0
        except (OSError, ValueError, KeyError) as error:
            print(f"{manifest}: {error}", flush=True)
            return 0, 0, 1

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for files, size, failed in pool.map(compact, manifests):
            count += files
            saved += size
            failures += failed
    print(json.dumps({"archived_files": count, "bytes_saved": saved, "failed_runs": failures}))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
