#!/usr/bin/env python3
"""Convert the two SCP1 .ts files into the .npz cache used by training.

The training entry point (tasks/uea/data.py) expects
``data/uea/SelfRegulationSCP1.npz`` with ``X`` of shape (N, 896, 6) and
``y`` of shape (N,). This script reads the raw SelfRegulationSCP1 TRAIN/TEST
.ts files, merges them, and writes exactly that cache.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_REPO = "sktime/tsc-datasets"


def _load_ts(path: Path):
    from sktime.datasets import load_from_tsfile

    try:
        X, y = load_from_tsfile(str(path), return_data_type="numpy3d")
    except TypeError:  # sktime < 1.0
        X, y = load_from_tsfile(str(path), return_type="numpy3d")
    return np.asarray(X), np.asarray(y)


def _forward_fill(X: np.ndarray) -> np.ndarray:
    if not np.isnan(X).any():
        return X
    for i in range(X.shape[0]):
        for c in range(X.shape[2]):
            series = X[i, :, c]
            mask = np.isnan(series)
            if not mask.any():
                continue
            idx = np.where(~mask, np.arange(len(series)), 0)
            np.maximum.accumulate(idx, out=idx)
            series[:] = series[idx]
            if np.isnan(series[0]):
                valid = np.where(~np.isnan(X[i, :, c]))[0]
                series[:] = series[valid[0]] if len(valid) else 0.0
    return X


def _ensure_file(path: Path) -> Path:
    if path.exists():
        return path
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit(
            f"{path} not found. Install huggingface-hub "
            "(`pip install huggingface-hub`) or download the file manually, e.g. "
            f"https://hf-mirror.com/datasets/{HF_REPO}/resolve/main/"
            f"SelfRegulationSCP1/{path.name}"
        )
    print(f"downloading {path.name} from {HF_REPO} ...")
    cached = Path(hf_hub_download(
        HF_REPO, f"SelfRegulationSCP1/{path.name}", repo_type="dataset"))
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(cached, path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "uea")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    train = _ensure_file(args.data_dir / "SelfRegulationSCP1_TRAIN.ts")
    test = _ensure_file(args.data_dir / "SelfRegulationSCP1_TEST.ts")

    X_train, y_train = _load_ts(train)
    X_test, y_test = _load_ts(test)
    X = np.concatenate([X_train, X_test], axis=0).transpose(0, 2, 1).astype(np.float32)
    labels = np.concatenate([y_train, y_test]).tolist()
    classes = sorted(set(labels))
    y = np.array([classes.index(label) for label in labels], dtype=np.int64)
    X = _forward_fill(X)

    out = args.out or args.data_dir / "SelfRegulationSCP1.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X, y=y)
    print(f"saved {out}: X={X.shape}, y={y.shape}, classes={classes}")


if __name__ == "__main__":
    main()
