"""Compare the autoencoder with JPEG at the same file size.

For each image: encode with the model, then find the JPEG quality whose file
is closest to (without exceeding, where possible) the model's code size, and
report size, bits per pixel, PSNR and SSIM for both. Optionally saves a
side-by-side crop (original | autoencoder | JPEG).
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .codec import decode, encode, load_model
from .data import load_image
from .metrics import psnr, ssim


def _to_pil(t: torch.Tensor) -> Image.Image:
    return Image.fromarray((t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def jpeg_at_size(img: Image.Image, target_bytes: int) -> tuple[bytes, int]:
    """Highest JPEG quality whose size is <= target (quality 1 if none fits)."""
    best, best_q = None, 1
    lo, hi = 1, 95
    while lo <= hi:
        q = (lo + hi) // 2
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        if buf.tell() <= target_bytes:
            best, best_q, lo = buf.getvalue(), q, q + 1
        else:
            hi = q - 1
    if best is None:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=1)
        best = buf.getvalue()
    return best, best_q


def _scores(x: torch.Tensor, y: torch.Tensor) -> dict:
    return {"psnr": float(psnr(x[None], y[None])), "ssim": float(ssim(x[None], y[None]))}


def compare(model, path: Path, crop: int = 512, save_dir: Path | None = None) -> dict:
    x = load_image(path)
    _, h, w = x.shape
    blob = encode(model, x)
    ae = decode(model, blob)
    original = _to_pil(x)
    jb, q = jpeg_at_size(original, len(blob))
    jp = torch.from_numpy(np.asarray(Image.open(io.BytesIO(jb)).convert("RGB"),
                                     dtype=np.float32) / 255).permute(2, 0, 1)
    px = h * w
    row = {
        "image": path.name, "size": [w, h], "raw_bytes": 3 * px,
        "autoencoder": {"bytes": len(blob), "bpp": 8 * len(blob) / px, **_scores(x, ae)},
        "jpeg": {"bytes": len(jb), "bpp": 8 * len(jb) / px, "quality": q, **_scores(x, jp)},
    }
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        i, j = max(0, (h - crop) // 2), max(0, (w - crop) // 2)
        tiles = [t[:, i:i + crop, j:j + crop] for t in (x, ae, jp)]
        _to_pil(torch.cat(tiles, dim=2)).save(save_dir / f"{path.stem}_orig_ae_jpeg.png")
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path, nargs="+", help="image files or one folder")
    p.add_argument("-m", "--model", type=Path, required=True)
    p.add_argument("--save-dir", type=Path, default=Path("results/compare"))
    p.add_argument("--out", type=Path, default=Path("results/compare.json"))
    a = p.parse_args()
    files = a.images
    if len(files) == 1 and files[0].is_dir():
        files = sorted(f for f in files[0].iterdir() if f.suffix.lower() in {".png", ".jpg"})
    model = load_model(a.model)
    rows = []
    for f in files:
        r = compare(model, f, save_dir=a.save_dir)
        rows.append(r)
        ae, jp = r["autoencoder"], r["jpeg"]
        print(f"{r['image']}: raw {r['raw_bytes']/1e6:.1f} MB | "
              f"AE {ae['bytes']/1e3:.0f} kB {ae['psnr']:.2f} dB SSIM {ae['ssim']:.3f} | "
              f"JPEG q{jp['quality']} {jp['bytes']/1e3:.0f} kB {jp['psnr']:.2f} dB SSIM {jp['ssim']:.3f}")
    m = lambda k, s: float(np.mean([r[k][s] for r in rows]))
    summary = {k: {s: m(k, s) for s in ("bpp", "psnr", "ssim")} for k in ("autoencoder", "jpeg")}
    print("mean:", json.dumps(summary))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "images": rows}, indent=2))


if __name__ == "__main__":
    main()
