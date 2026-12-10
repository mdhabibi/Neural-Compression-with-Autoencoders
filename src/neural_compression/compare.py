"""Compare the autoencoder with standard codecs at the same file size.

For each image: encode with the model, then, for each codec (JPEG, WebP, AVIF),
find the highest quality whose file fits in the model's code size, and report
size, bits per pixel, PSNR and SSIM. Optionally saves a side-by-side crop
(original | autoencoder | codecs...).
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


CODECS = {"jpeg": "JPEG", "webp": "WEBP", "avif": "AVIF"}
_FEATURE = {"jpeg": "jpg", "webp": "webp", "avif": "avif"}  # Pillow's feature names


def available_codecs() -> list[str]:
    from PIL import features

    return [c for c in CODECS if features.check(_FEATURE[c])]


def _save(img: Image.Image, fmt: str, q: int) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, quality=q)
    return buf.getvalue()


def codec_at_size(img: Image.Image, codec: str, target_bytes: int) -> tuple[bytes, int]:
    """Highest quality (1-95) whose file is <= target; quality 1 if none fits."""
    fmt = CODECS[codec]
    best, best_q, lo, hi = None, 1, 1, 95
    while lo <= hi:
        q = (lo + hi) // 2
        data = _save(img, fmt, q)
        if len(data) <= target_bytes:
            best, best_q, lo = data, q, q + 1
        else:
            hi = q - 1
    return (best if best is not None else _save(img, fmt, 1)), best_q


def jpeg_at_size(img: Image.Image, target_bytes: int) -> tuple[bytes, int]:
    return codec_at_size(img, "jpeg", target_bytes)


def _scores(x: torch.Tensor, y: torch.Tensor) -> dict:
    return {"psnr": float(psnr(x[None], y[None])), "ssim": float(ssim(x[None], y[None]))}


def compare(model, path: Path, crop: int = 512, save_dir: Path | None = None,
            codecs: list[str] | None = None) -> dict:
    codecs = codecs or available_codecs()
    x = load_image(path)
    _, h, w = x.shape
    px = h * w
    blob = encode(model, x)
    ae = decode(model, blob)
    original = _to_pil(x)
    row = {"image": path.name, "size": [w, h], "raw_bytes": 3 * px,
           "autoencoder": {"bytes": len(blob), "bpp": 8 * len(blob) / px, **_scores(x, ae)}}
    recons = [x, ae]
    for c in codecs:
        data, q = codec_at_size(original, c, len(blob))
        y = torch.from_numpy(np.asarray(Image.open(io.BytesIO(data)).convert("RGB"),
                                        dtype=np.float32) / 255).permute(2, 0, 1)
        row[c] = {"bytes": len(data), "bpp": 8 * len(data) / px, "quality": q, **_scores(x, y)}
        recons.append(y)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        i, j = max(0, (h - crop) // 2), max(0, (w - crop) // 2)
        tiles = [t[:, i:i + crop, j:j + crop] for t in recons]
        name = "_".join(["orig", "ae", *codecs])
        _to_pil(torch.cat(tiles, dim=2)).save(save_dir / f"{path.stem}_{name}.png")
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path, nargs="+", help="image files or one folder")
    p.add_argument("-m", "--model", type=Path,
                   help="v1 autoencoder or v2 learned-codec checkpoint")
    p.add_argument("--save-dir", type=Path, default=Path("results/compare"))
    p.add_argument("--out", type=Path, default=Path("results/compare.json"))
    p.add_argument("--held-out", type=float, default=None, metavar="FRACTION",
                   help="with a folder: only the first FRACTION of sorted files, i.e. the "
                        "images the training script held out (default split 0.2)")
    p.add_argument("--codecs", nargs="+", default=None, help="default: jpeg webp avif")
    p.add_argument("--pretrained", default=None, metavar="ARCH:QUALITY",
                   help="evaluate a CompressAI zoo model instead of -m, e.g. mbt2018-mean:3")
    a = p.parse_args()
    files = a.images
    if len(files) == 1 and files[0].is_dir():
        files = sorted(f for f in files[0].iterdir() if f.suffix.lower() in {".png", ".jpg"})
        if a.held_out:
            files = files[:max(1, int(len(files) * a.held_out))]
    codecs = a.codecs or available_codecs()
    print("codecs:", ", ".join(codecs))
    if not (a.model or a.pretrained):
        p.error("give -m CHECKPOINT or --pretrained ARCH:QUALITY")
    model = load_model(a.model) if a.model else None
    if a.pretrained:
        from .learned import load_pretrained

        name, q = a.pretrained.rsplit(":", 1)
        model = load_pretrained(name, int(q))
    rows = []
    for f in files:
        r = compare(model, f, save_dir=a.save_dir, codecs=codecs)
        rows.append(r)
        parts = [f"{k.upper() if k != 'autoencoder' else 'AE'}"
                 f"{' q' + str(r[k]['quality']) if 'quality' in r[k] else ''} "
                 f"{r[k]['bytes']/1e3:.0f} kB {r[k]['psnr']:.2f} dB SSIM {r[k]['ssim']:.3f}"
                 for k in ["autoencoder", *codecs]]
        print(f"{r['image']}: raw {r['raw_bytes']/1e6:.1f} MB | " + " | ".join(parts), flush=True)
    m = lambda k, s: float(np.mean([r[k][s] for r in rows]))
    summary = {k: {s: m(k, s) for s in ("bpp", "psnr", "ssim")} for k in ["autoencoder", *codecs]}
    print(f"\nmean over {len(rows)} images (bits/pixel, PSNR dB, SSIM):")
    for k, v in summary.items():
        print(f"  {k:12s} {v['bpp']:.3f} bpp  {v['psnr']:.2f} dB  {v['ssim']:.3f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "images": rows}, indent=2))


if __name__ == "__main__":
    main()
