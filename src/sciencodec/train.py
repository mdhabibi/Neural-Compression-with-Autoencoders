"""Rate-distortion training: loss = lambda * MSE + bits-per-value."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .codec import Codec
from .data import PatchDataset, gaussian_random_field, load_raw, lognormal_field
from .model import FieldHyperprior


def rd_loss(out: dict, x: torch.Tensor, lmbda: float) -> tuple[torch.Tensor, float, float]:
    n = x.numel()
    bpv = sum(torch.log(l).sum() for l in out["likelihoods"].values()) / (-math.log(2) * n)
    mse = torch.mean((out["x_hat"] - x) ** 2)
    return lmbda * mse + bpv, float(bpv), float(mse)


def synthetic_fields(n: int, size: int, seed: int) -> list[np.ndarray]:
    fields = []
    for i in range(n):
        slope = -2.0 - (i % 4) * 0.5
        fields.append(gaussian_random_field((size, size), slope=slope, seed=seed + i))
        fields.append(np.log(lognormal_field((size, size), seed=seed + 10_000 + i)))
    return fields


def train(fields: list[np.ndarray], out: Path, lmbda: float = 200.0, steps: int = 2000,
          batch: int = 16, patch: int = 64, lr: float = 1e-4, N: int = 64, M: int = 96,
          seed: int = 0, log_every: int = 100) -> Codec:
    torch.manual_seed(seed)
    model = FieldHyperprior(N=N, M=M)
    main = [p for n, p in model.named_parameters() if not n.endswith(".quantiles")]
    aux = [p for n, p in model.named_parameters() if n.endswith(".quantiles")]
    opt = torch.optim.Adam(main, lr=lr)
    aux_opt = torch.optim.Adam(aux, lr=1e-3)
    loader = DataLoader(PatchDataset(fields, patch, steps * batch, seed), batch_size=batch)
    model.train()
    for step, x in enumerate(loader, 1):
        opt.zero_grad()
        aux_opt.zero_grad()
        loss, bpv, mse = rd_loss(model(x), x, lmbda)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(main, 1.0)
        opt.step()
        model.aux_loss().backward()
        aux_opt.step()
        if step % log_every == 0:
            print(f"step {step:5d}  loss {loss.item():.4f}  bpv {bpv:.3f}  mse {mse:.5f}", flush=True)
    codec = Codec(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    codec.save(out)
    return codec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", nargs="*", help="raw .f32 files (SDRBench); omit for synthetic fields")
    p.add_argument("--shape", type=int, nargs="+", help="C-order shape of each raw file")
    p.add_argument("--out", type=Path, default=Path("checkpoints/hyperprior.pt"))
    p.add_argument("--lmbda", type=float, default=200.0)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args()
    if a.data:
        fields = [load_raw(f, tuple(a.shape)) for f in a.data]
    else:
        fields = synthetic_fields(8, 256, seed=0)
    train(fields, a.out, a.lmbda, a.steps, a.batch, lr=a.lr)


if __name__ == "__main__":
    main()
