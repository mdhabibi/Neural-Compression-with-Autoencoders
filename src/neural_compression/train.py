"""Train an autoencoder with MSE loss, Adam, LR-on-plateau and early stopping."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .data import ImagePatches, emnist
from .metrics import psnr
from .models import ConvAutoencoder, EMNISTAutoencoder
from .tracking import Tracker


def fit(model: torch.nn.Module, train: Dataset, val: Dataset, epochs: int, batch: int,
        lr: float, out: Path, patience: int = 3, device: str = "cpu",
        tracker: Tracker | None = None, warmup_steps: int = 0) -> dict:
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    tl = DataLoader(train, batch_size=batch, shuffle=True)
    vl = DataLoader(val, batch_size=batch)
    history, best, bad, step = [], float("inf"), 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        tot = n = 0
        for (x,) in tl:
            x = x.to(device)
            if step < warmup_steps:
                # Linear warmup: large early updates can kill the ReLU bottleneck.
                opt.param_groups[0]["lr"] = lr * (step + 1) / warmup_steps
            step += 1
            loss = torch.mean((model(x) - x) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        model.eval()
        vtot = vn = vp = 0.0
        with torch.no_grad():
            for (x,) in vl:
                x = x.to(device)
                y = model(x)
                vtot += torch.mean((y - x) ** 2).item() * len(x)
                vp += psnr(x, y).sum().item()
                vn += len(x)
        row = {"epoch": epoch, "train_loss": tot / n, "val_loss": vtot / vn, "val_psnr": vp / vn}
        history.append(row)
        print(json.dumps(row), flush=True)
        if tracker:
            tracker.metrics({k: v for k, v in row.items() if k != "epoch"} |
                            {"lr": opt.param_groups[0]["lr"]}, step=epoch)
        sched.step(row["val_loss"])
        if row["val_loss"] < best:
            best, bad = row["val_loss"], 0
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": getattr(model, "config", {}), "state_dict": model.state_dict()}, out)
        else:
            bad += 1
            if bad >= patience:
                break
    hist = out.with_suffix(".history.json")
    hist.write_text(json.dumps(history, indent=2))
    if tracker:
        tracker.metrics({"best_val_loss": best}, step=len(history))
        tracker.artifact(out)
        tracker.artifact(hist)
    return {"best_val_loss": best, "epochs": len(history)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    e = sub.add_parser("emnist")
    e.add_argument("--root", required=True, help="folder with emnist-balanced-*.gz")
    e.add_argument("--variant", type=int, default=1)
    e.add_argument("--epochs", type=int, default=15)
    e.add_argument("--batch", type=int, default=128)
    h = sub.add_parser("images")
    h.add_argument("--folder", required=True)
    h.add_argument("--latent-channels", type=int, default=8)
    h.add_argument("--stages", type=int, default=4)
    h.add_argument("--patch", type=int, default=128)
    h.add_argument("--epochs", type=int, default=60)
    h.add_argument("--patches-per-epoch", type=int, default=16_000)
    h.add_argument("--val-fraction", type=float, default=0.2)
    h.add_argument("--batch", type=int, default=16)
    e.add_argument("--lr", type=float, default=1e-3)
    h.add_argument("--lr", type=float, default=1e-3)
    for s in (e, h):
        s.add_argument("--out", type=Path)
        s.add_argument("--patience", type=int, default=3 if s is e else 8)
        # Without warmup, the Dense(32)+ReLU bottleneck of the EMNIST models often
        # dies in the first ~100 steps at lr 1e-3 and the model outputs blank images.
        s.add_argument("--warmup-steps", type=int, default=500)
        s.add_argument("--no-mlflow", action="store_true", help="disable MLflow tracking")
        s.add_argument("--experiment", default=None, help="MLflow experiment name")
        s.add_argument("--tracking-uri", default=None, help="default: sqlite:///mlflow.db")
    a = p.parse_args()
    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {dev}", flush=True)
    tracker = Tracker(not a.no_mlflow, a.experiment or f"autoencoder-{a.task}", a.tracking_uri)
    params = {k: v for k, v in vars(a).items()
              if k not in {"no_mlflow", "experiment", "tracking_uri"}} | {"device": dev}
    if a.task == "emnist":
        model = EMNISTAutoencoder(a.variant)
        model.config = {"kind": "emnist", "variant": a.variant}
        out = a.out or Path(f"checkpoints/emnist_model{a.variant:02d}.pt")
        with tracker.run(f"model{a.variant:02d}", params):
            fit(model, emnist(a.root, train=True), emnist(a.root, train=False),
                a.epochs, a.batch, a.lr, out, a.patience, dev, tracker, a.warmup_steps)
    else:
        files = sorted(x for x in Path(a.folder).iterdir() if x.suffix.lower() == ".png")
        cut = max(1, int(len(files) * a.val_fraction))
        train = ImagePatches(a.folder, a.patch, a.patches_per_epoch, files=files[cut:])
        val = ImagePatches(a.folder, a.patch, 1000, files=files[:cut], seed=1, fixed=True)
        model = ConvAutoencoder(latent_channels=a.latent_channels, stages=a.stages)
        model.config = {"kind": "conv", "latent_channels": a.latent_channels, "stages": a.stages}
        out = a.out or Path(f"checkpoints/conv_s{a.stages}_c{a.latent_channels}.pt")
        with tracker.run(f"conv_s{a.stages}_c{a.latent_channels}",
                         params | {"compression_ratio": model.compression_ratio()}):
            fit(model, train, val, a.epochs, a.batch, a.lr, out, a.patience, dev, tracker, a.warmup_steps)


if __name__ == "__main__":
    main()
