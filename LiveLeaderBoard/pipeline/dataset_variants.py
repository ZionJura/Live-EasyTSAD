"""Prepare and verify the PSM forward-fill benchmark dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


PSM_VARIANT = "PSM-ffill-v1"
FILES = ("train.npy", "test.npy", "train_label.npy", "test_label.npy", "info.json")
POLICY = "per-channel-forward-fill-train-only"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def variant_metadata(root, dataset_type, dataset, *, verify=False):
    is_psm = (dataset_type, dataset) == ("MTS", PSM_VARIANT)
    is_time_text = dataset_type in ("UTS", "MTS") and dataset.startswith("MindTS-")
    if not is_psm and not is_time_text:
        return None
    curve = Path(root) / dataset_type / dataset / "AllInOne"
    record = json.loads((curve / "variant.json").read_text())
    hashes = record.get("files", {})
    if is_psm:
        expected_policy, source = POLICY, "PSM"
        expected_files = set(FILES)
    else:
        expected_policy, source = "official-time-text-train-test-split", dataset
        expected_files = set(FILES) | {f"{split}_{kind}.npy" for split in ("train", "test") for kind in ("text", "time")}
    if (record.get("version") != 1 or record.get("dataset") != dataset
            or record.get("base_dataset") != source or record.get("policy") != expected_policy
            or set(hashes) != expected_files or (is_time_text and record.get("modalities") != ["numeric", "text"])):
        raise ValueError(f"Invalid dataset provenance for {dataset}")
    if verify and any(file_sha256(curve / name) != hashes[name] for name in expected_files):
        raise ValueError(f"Files do not match dataset provenance for {dataset}")
    return record


def prepare_psm(root):
    import numpy as np

    mts = Path(root) / "MTS"
    source = mts / "PSM" / "AllInOne"
    target = mts / PSM_VARIANT
    if target.exists():
        return variant_metadata(root, "MTS", PSM_VARIANT, verify=True)

    train = np.load(source / "train.npy", allow_pickle=False)
    test = np.load(source / "test.npy", allow_pickle=False)
    if (train.ndim != 2 or not train.size or test.ndim != 2 or train.shape[1] != test.shape[1]
            or np.isinf(train).any() or not np.isfinite(test).all()):
        raise ValueError("Expected PSM training data with NaNs and a finite test split")
    missing = np.isnan(train)
    if missing[0].any():
        raise ValueError("PSM has leading NaNs, which have no previous observation for forward fill")
    previous = np.maximum.accumulate(np.where(missing, 0, np.arange(len(train))[:, None]), axis=0)
    filled = np.take_along_axis(train, previous, axis=0)
    with tempfile.TemporaryDirectory(prefix=".prepare-psm-", dir=mts) as work:
        stage = Path(work) / PSM_VARIANT
        curve = stage / "AllInOne"
        curve.mkdir(parents=True)
        for name in FILES:
            if name != "train.npy":
                shutil.copyfile(source / name, curve / name)
        np.save(curve / "train.npy", filled, allow_pickle=False)
        metadata = {"version": 1, "dataset": PSM_VARIANT, "base_dataset": "PSM", "policy": POLICY,
                    "n_filled": int(missing.sum()), "source_train_sha256": file_sha256(source / "train.npy"),
                    "files": {name: file_sha256(curve / name) for name in FILES}}
        (curve / "variant.json").write_text(json.dumps(metadata, indent=2) + "\n")
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise
    return variant_metadata(root, "MTS", PSM_VARIANT, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path(__file__).resolve().parents[2] / "datasets")
    args = parser.parse_args()
    print(json.dumps(prepare_psm(args.dataset_dir), indent=2))
