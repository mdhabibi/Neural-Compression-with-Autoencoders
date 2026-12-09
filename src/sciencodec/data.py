"""Data loading, synthetic fields and training patches."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_raw(path: str | Path, shape: tuple[int, ...], dtype: str = "<f4") -> np.ndarray:
    """Load a headerless binary file (the SDRBench .f32/.dat convention).

    SDRBench lists dimensions fastest-varying first; pass ``shape`` in C order
    (slowest first), i.e. reversed relative to the SDRBench table.
    """
    arr = np.fromfile(path, dtype=dtype)
    expected = int(np.prod(shape))
    if arr.size != expected:
        raise ValueError(f"{path}: {arr.size} values, shape {shape} needs {expected}")
    return arr.reshape(shape).astype(np.float32)


def gaussian_random_field(shape: tuple[int, ...], slope: float = -3.0,
                          seed: int | None = None) -> np.ndarray:
    """Isotropic Gaussian random field with power spectrum P(k) ~ k**slope."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(shape)
    freqs = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    k = np.sqrt(sum(f ** 2 for f in freqs))
    k[(0,) * len(shape)] = np.inf
    amp = k ** (slope / 2.0)
    field = np.real(np.fft.ifftn(np.fft.fftn(noise) * amp))
    field = (field - field.mean()) / field.std()
    return field.astype(np.float32)


def lognormal_field(shape: tuple[int, ...], seed: int | None = None) -> np.ndarray:
    """Positive, heavy-tailed field resembling a cosmological density slice."""
    return np.exp(gaussian_random_field(shape, slope=-2.5, seed=seed)).astype(np.float32)


class PatchDataset(Dataset):
    """Random normalised 2D patches drawn from a list of 2D (or sliced 3D) fields."""

    def __init__(self, fields: list[np.ndarray], patch: int = 64, n_samples: int = 10_000,
                 seed: int = 0):
        self.slices = []
        for f in fields:
            if f.ndim == 2:
                self.slices.append(f)
            elif f.ndim == 3:
                self.slices.extend(f[i] for i in range(f.shape[0]))
            else:
                raise ValueError("fields must be 2D or 3D")
        self.patch = patch
        self.n = n_samples
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        s = self.slices[self.rng.integers(len(self.slices))]
        h, w = s.shape
        i = self.rng.integers(0, h - self.patch + 1)
        j = self.rng.integers(0, w - self.patch + 1)
        p = s[i:i + self.patch, j:j + self.patch]
        p = (p - p.mean()) / (p.std() + 1e-8)
        return torch.from_numpy(np.ascontiguousarray(p, dtype=np.float32))[None]
