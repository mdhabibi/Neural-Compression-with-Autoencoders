"""Reconstruction metrics on tensors in [0, 1], shape (N, C, H, W)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return ((x - y) ** 2).flatten(1).mean(1)


def psnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(1.0 / mse(x, y).clamp_min(1e-12))


def ssim(x: torch.Tensor, y: torch.Tensor, window: int = 7) -> torch.Tensor:
    """Mean SSIM per image with a uniform window (as skimage's default)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ch = x.shape[1]
    k = torch.ones(ch, 1, window, window, device=x.device) / window ** 2
    f = lambda t: F.conv2d(t, k, groups=ch)
    mx, my = f(x), f(y)
    n = window ** 2
    cov = n / (n - 1)
    vx = (f(x * x) - mx ** 2) * cov
    vy = (f(y * y) - my ** 2) * cov
    vxy = (f(x * y) - mx * my) * cov
    s = ((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return s.flatten(1).mean(1)
