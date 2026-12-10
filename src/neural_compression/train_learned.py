"""Train rate-aware learned codecs (v2), one model per quality level.

    python -m neural_compression.train_learned --folder data/DIV2K_valid_HR --qualities 1 2 3 4

Each quality level uses CompressAI's lambda for that level, so a sweep traces a
rate-distortion curve. Every run is logged to MLflow (experiment
``learned-codec``): bits per pixel, PSNR and loss per epoch, plus the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import ImagePatches
from .learned import ARCHITECTURES, LAMBDAS, build_model, rd_loss, split_parameters
from .metrics import psnr
from .tracking import Tracker


def fit_learned(model, train, val, lmbda: float, epochs: int, batch: int, lr: float,
                out: Path, patience: int = 10, device: str = "cpu",
                tracker: Tracker | None = None) -> dict:
    model.to(device)
    main, aux = split_parameters(model)
    opt = torch.optim.Adam(main, lr=lr)
    aux_opt = torch.optim.Adam(aux, lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    tl = DataLoader(train, batch_size=batch, shuffle=True)
    vl = DataLoader(val, batch_size=batch)
    history, best, bad = [], float("inf"), 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        sums = {"loss": 0.0, "bpp": 0.0, "mse": 0.0}
        n = 0
        for (x,) in tl:
            x = x.to(device)
            opt.zero_grad()
            aux_opt.zero_grad()
            r = rd_loss(model(x), x, lmbda)
            r["loss"].backward()
            torch.nn.utils.clip_grad_norm_(main, 1.0)
            opt.step()
            model.aux_loss().backward()
            aux_opt.step()
            for k in sums:
                sums[k] += r[k].item() * len(x)
            n += len(x)
        model.eval()
        v = {"loss": 0.0, "bpp": 0.0, "psnr": 0.0}
        vn = 0
        with torch.no_grad():
            for (x,) in vl:
                x = x.to(device)
                o = model(x)
                r = rd_loss(o, x, lmbda)
                v["loss"] += r["loss"].item() * len(x)
                v["bpp"] += r["bpp"].item() * len(x)
                v["psnr"] += psnr(x, o["x_hat"].clamp(0, 1)).sum().item()
                vn += len(x)
        row = {"epoch": epoch, "train_loss": sums["loss"] / n, "train_bpp": sums["bpp"] / n,
               "val_loss": v["loss"] / vn, "val_bpp": v["bpp"] / vn, "val_psnr": v["psnr"] / vn,
               "aux_loss": model.aux_loss().item()}
        history.append(row)
        print(json.dumps(row), flush=True)
        if epoch == 1:
            per = time.time() - t0
            print(f"~{per / 60:.1f} min/epoch; at most {per * (epochs - 1) / 3600:.1f} h left "
                  f"(early stopping after {patience} epochs without improvement)", flush=True)
        if tracker:
            tracker.metrics({k: x for k, x in row.items() if k != "epoch"} |
                            {"lr": opt.param_groups[0]["lr"]}, step=epoch)
        sched.step(row["val_loss"])
        if row["val_loss"] < best:
            best, bad = row["val_loss"], 0
            _save(model, out)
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


def _save(model, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": model.config, "state_dict": state}, out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", required=True)
    p.add_argument("--arch", default="mbt2018-mean", choices=sorted(ARCHITECTURES))
    p.add_argument("--qualities", type=int, nargs="+", default=[3], choices=sorted(LAMBDAS))
    p.add_argument("--N", type=int, default=128)
    p.add_argument("--M", type=int, default=192)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patches-per-epoch", type=int, default=8000)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--experiment", default="learned-codec")
    p.add_argument("--tracking-uri", default=None)
    a = p.parse_args()

    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {dev}", flush=True)
    files = sorted(x for x in Path(a.folder).iterdir() if x.suffix.lower() == ".png")
    cut = max(1, int(len(files) * a.val_fraction))  # same held-out split as v1
    train = ImagePatches(a.folder, a.patch, a.patches_per_epoch, files=files[cut:])
    val = ImagePatches(a.folder, a.patch, 400, files=files[:cut], seed=1, fixed=True)
    tracker = Tracker(not a.no_mlflow, a.experiment, a.tracking_uri)
    for q in a.qualities:
        torch.manual_seed(q)
        model = build_model(a.arch, a.N, a.M)
        out = Path(f"checkpoints/{a.arch}_q{q}.pt")
        params = {k: v for k, v in vars(a).items()
                  if k not in {"no_mlflow", "experiment", "tracking_uri", "qualities"}}
        with tracker.run(f"{a.arch}-q{q}", params | {"quality": q, "lambda": LAMBDAS[q],
                                                    "device": dev}):
            fit_learned(model, train, val, LAMBDAS[q], a.epochs, a.batch, a.lr, out,
                        a.patience, dev, tracker)


if __name__ == "__main__":
    main()
