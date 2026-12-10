"""Datasets: EMNIST (idx .gz files) and folders of high-resolution images."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset


def read_idx_images(path: str | Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    n, h, w = (int.from_bytes(data[i:i + 4], "big") for i in (4, 8, 12))
    imgs = np.frombuffer(data, np.uint8, offset=16).reshape(n, h, w)
    return imgs.transpose(0, 2, 1)  # EMNIST is stored transposed


def emnist(root: str | Path, split: str = "balanced", train: bool = True) -> TensorDataset:
    part = "train" if train else "test"
    imgs = read_idx_images(Path(root) / f"emnist-{split}-{part}-images-idx3-ubyte.gz")
    x = torch.from_numpy(imgs.astype(np.float32) / 255.0)[:, None]
    return TensorDataset(x)


def load_image(path: str | Path) -> torch.Tensor:
    from PIL import Image

    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1).contiguous()


class ImagePatches(Dataset):
    """Random crops from a folder of images (all loaded into memory once)."""

    def __init__(self, folder: str | Path, patch: int = 128, n_samples: int = 20_000,
                 files: list[Path] | None = None, seed: int = 0, fixed: bool = False):
        files = files or sorted(p for p in Path(folder).iterdir()
                                if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        self.images = [load_image(p) for p in files]
        self.patch, self.n = patch, n_samples
        self.rng = np.random.default_rng(seed)
        # fixed=True draws the crops once, so validation scores are comparable
        # across epochs instead of changing with every random draw.
        self.fixed = [self._crop(augment=False) for _ in range(n_samples)] if fixed else None

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        if self.fixed is not None:
            return (self.fixed[idx],)
        return (self._crop(),)

    def _crop(self, augment: bool = True) -> torch.Tensor:
        img = self.images[self.rng.integers(len(self.images))]
        _, h, w = img.shape
        i = self.rng.integers(0, h - self.patch + 1)
        j = self.rng.integers(0, w - self.patch + 1)
        crop = img[:, i:i + self.patch, j:j + self.patch]
        if augment and self.rng.random() < 0.5:
            crop = crop.flip(-1)
        return crop
