"""SCP1 (SelfRegulationSCP1) loader following the LinOSS protocol.

The UEA archive provides official train/test splits, but the long-range
benchmark protocol used in the paper (Rusch & Rus, 2025) merges them and
re-splits 70/15/15 with stratification.  Data is cached as ``.npz`` after the
first download.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def _download(name: str, data_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    try:
        from sktime.datasets import load_UCR_UEA_dataset
    except ImportError:
        from aeon.datasets import load_classification
        X, y = load_classification(name)
        X = X.transpose(0, 2, 1).astype(np.float32)
        classes = sorted(set(y))
        return X, np.array([classes.index(c) for c in y], dtype=np.int64)

    X_train, y_train = load_UCR_UEA_dataset(name=name, split="train", return_type="numpy3d")
    X_test, y_test = load_UCR_UEA_dataset(name=name, split="test", return_type="numpy3d")
    X = np.concatenate([X_train, X_test], axis=0).transpose(0, 2, 1).astype(np.float32)
    labels = np.concatenate([y_train, y_test])
    classes = sorted(set(labels))
    y = np.array([classes.index(c) for c in labels], dtype=np.int64)
    return X, y


def load_scp1(data_dir: str = "./data/uea") -> Tuple[np.ndarray, np.ndarray]:
    """Return X (N, 896, 6) float32 and y (N,) int64."""
    cache = os.path.join(data_dir, "SelfRegulationSCP1.npz")
    if os.path.exists(cache):
        data = np.load(cache)
        return data["X"], data["y"]

    X, y = _download("SelfRegulationSCP1", data_dir)

    if np.isnan(X).any():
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

    os.makedirs(data_dir, exist_ok=True)
    np.savez(cache, X=X, y=y)
    print(f"cached {cache}: X={X.shape}, y={y.shape}")
    return X, y


def stratified_split(
    y: np.ndarray, train_ratio: float = 0.7, val_ratio: float = 0.15,
    test_ratio: float = 0.15, seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.model_selection import StratifiedShuffleSplit

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    n = len(y)
    split1 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio,
                                    random_state=seed)
    train_idx, rest_idx = next(split1.split(np.zeros(n), y))

    split2 = StratifiedShuffleSplit(
        n_splits=1, test_size=test_ratio / (val_ratio + test_ratio),
        random_state=seed)
    val_rel, test_rel = next(split2.split(np.zeros(len(rest_idx)), y[rest_idx]))
    return train_idx, rest_idx[val_rel], rest_idx[test_rel]


def normalize(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray):
    """Per-channel z-score, statistics fit on the training split only."""
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return ((X_train - mean) / std, (X_val - mean) / std, (X_test - mean) / std)


class UEADataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]
