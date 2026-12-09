"""Internal-wave sound-speed-profile (SSP) benchmark.

Synthetic data following Appendix G.1 of the paper: eight internal-wave modes
superimposed on a Gaussian thermocline envelope, advected temperature and
salinity profiles, and the Coppens sound-speed equation.  The task is
many-to-one: a 10-step history of the 80-depth profile predicts the next one.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def generate_ssp_data(
    output_path: Optional[str] = None,
    time_samples: int = 300,
    seq_length: int = 10,
    n_depths: int = 80,
    time_interval: float = 30.0,
    train_ratio: float = 0.8,
    seed: int = 42,
    noise_level: float = 1.0,
) -> dict:
    """Generate the SW06-calibrated SSP dataset.

    Returns a dict with ``sound_speed``, ``X_train``, ``y_train``, ``X_test``,
    ``y_test`` and the per-depth normalization statistics.  If ``output_path``
    is given the arrays are also written to an ``.npz`` file.
    """
    np.random.seed(seed)
    depths = np.arange(1, n_depths + 1, 1.0)
    time_axis = np.arange(time_samples) * time_interval

    displacement = np.zeros((n_depths, time_samples))
    wave_params = [
        (8.0, 600, 0.0, 0.05), (5.0, 1200, np.pi / 4, 0.08),
        (3.0, 1800, np.pi / 3, 0.03), (2.0, 300, np.pi / 2, 0.1),
        (1.5, 180, 0.5, 0.15), (1.2, 450, np.pi / 6, 0.12),
        (0.8, 900, np.pi / 5, 0.06), (0.6, 2400, np.pi / 8, 0.04),
    ]
    for amp, period, phase, k_z in wave_params:
        omega = 2 * np.pi / period
        for i, d in enumerate(depths):
            envelope = np.exp(-((d - 30) ** 2) / (2 * 15 ** 2))
            displacement[i, :] += amp * envelope * np.sin(omega * time_axis + k_z * d + phase)

    noise_scale = 0.5 * np.sqrt(300 / time_samples) * noise_level
    displacement += np.random.randn(n_depths, time_samples) * noise_scale

    temperature = np.zeros((n_depths, time_samples))
    t_surface, t_bottom = 20.0, 9.0
    for i, d in enumerate(depths):
        t_bg = (t_surface + t_bottom) / 2 - (t_surface - t_bottom) / 2 * np.tanh((d - 30) / 15)
        dt_dz = -(t_surface - t_bottom) / (2 * 15) * (1 - np.tanh((d - 30) / 15) ** 2)
        temperature[i, :] = t_bg - dt_dz * displacement[i, :]
    temperature += np.random.randn(n_depths, time_samples) * 0.1 * np.sqrt(300 / time_samples) * noise_level

    salinity = np.zeros((n_depths, time_samples))
    s_surface, s_bottom = 32.5, 34.5
    for i, d in enumerate(depths):
        s_bg = (s_surface + s_bottom) / 2 + (s_bottom - s_surface) / 2 * np.tanh((d - 35) / 20)
        ds_dz = (s_bottom - s_surface) / (2 * 20) * (1 - np.tanh((d - 35) / 20) ** 2)
        salinity[i, :] = s_bg - ds_dz * displacement[i, :]
    salinity += np.random.randn(n_depths, time_samples) * 0.05 * np.sqrt(300 / time_samples) * noise_level

    z = np.tile(depths.reshape(-1, 1), (1, time_samples))
    t, s = temperature, salinity
    v0 = (1449.05 + 4.57 * t - 0.0521 * t ** 2 + 0.00023 * t ** 3
          + (1.333 - 0.0126 * t + 0.00009 * t ** 2) * (s - 35.0))
    sound_speed = (v0 + (16.23 + 0.0253 * t) * 0.001 * z
                   + (0.213 - 0.01 * t) * 1e-6 * z ** 2
                   + (0.016 + 0.0002 * (s - 35)) * (s - 35) * 1e-5 * t * z)

    n_train = int(time_samples * train_ratio)
    train, test = sound_speed[:, :n_train], sound_speed[:, n_train:]
    mean = np.mean(train, axis=1, keepdims=True)
    std = np.std(train, axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    train_n, test_n = (train - mean) / std, (test - mean) / std

    x_train, y_train, x_test, y_test = [], [], [], []
    for d in range(n_depths):
        for i in range(train_n.shape[1] - seq_length):
            x_train.append(train_n[d, i:i + seq_length])
            y_train.append(train_n[d, i + seq_length])
        for i in range(test_n.shape[1] - seq_length):
            x_test.append(test_n[d, i:i + seq_length])
            y_test.append(test_n[d, i + seq_length])

    dataset = dict(
        sound_speed=sound_speed, temperature=temperature, salinity=salinity,
        depths=depths, time_axis=time_axis,
        X_train=np.asarray(x_train), y_train=np.asarray(y_train),
        X_test=np.asarray(x_test), y_test=np.asarray(y_test),
        mean=mean.flatten(), std=std.flatten(),
        time_samples=time_samples, seq_length=seq_length, train_ratio=train_ratio,
    )
    if output_path:
        np.savez(output_path, **dataset)
    return dataset


class SSPDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray,
                 depths: Optional[np.ndarray] = None):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.depths = (None if depths is None
                       else torch.as_tensor(depths, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple:
        if self.depths is None:
            return self.X[idx], self.y[idx]
        return self.X[idx], self.y[idx], self.depths[idx]
