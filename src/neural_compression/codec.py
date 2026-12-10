"""Store and stream images as compact latent codes.

``encode`` runs the encoder, quantises the latent to 8 bits and writes it with
zlib; ``decode`` reverses this and runs the decoder.
"""
from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_image
from .models import ConvAutoencoder, EMNISTAutoencoder

MAGIC = b"NCAE"


def load_model(path: str | Path) -> torch.nn.Module:
    ckpt = torch.load(path, map_location="cpu")
    cfg = dict(ckpt["config"])
    kind = cfg.pop("kind")
    if kind == "learned":
        from .learned import build_model

        model = build_model(cfg["arch"], cfg["N"], cfg["M"])
        model.load_state_dict(ckpt["state_dict"])
        model.update(force=True)
        return model.eval()
    model = EMNISTAutoencoder(**cfg) if kind == "emnist" else ConvAutoencoder(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.config = ckpt["config"]
    return model.eval()


def _is_learned(model) -> bool:
    return getattr(model, "config", {}).get("kind") == "learned"


@torch.no_grad()
def encode(model, img: torch.Tensor) -> bytes:
    """img: (C, H, W) in [0, 1]. Pads to a multiple of the model's factor."""
    if _is_learned(model):
        from . import learned

        return learned.encode(model, img)
    _, h, w = img.shape
    f = model.factor
    x = F.pad(img[None], (0, (-w) % f, 0, (-h) % f), mode="replicate")
    z = model.encoder(x)[0]  # sigmoid output in [0, 1]
    q = torch.round(z * 255).to(torch.uint8).numpy()
    header = json.dumps({"h": h, "w": w, "shape": list(q.shape)}).encode()
    return MAGIC + struct.pack("<I", len(header)) + header + zlib.compress(q.tobytes(), 9)


@torch.no_grad()
def decode(model, blob: bytes) -> torch.Tensor:
    if _is_learned(model):
        from . import learned

        return learned.decode(model, blob)
    if blob[:4] != MAGIC:
        raise ValueError("not an NCAE stream")
    (n,) = struct.unpack_from("<I", blob, 4)
    hdr = json.loads(blob[8:8 + n])
    q = np.frombuffer(zlib.decompress(blob[8 + n:]), np.uint8).reshape(hdr["shape"])
    z = torch.from_numpy(q.astype(np.float32) / 255.0)[None]
    return model.decoder(z)[0, :, :hdr["h"], :hdr["w"]].clamp(0, 1)


def main() -> None:
    p = argparse.ArgumentParser(prog="ncae")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("encode", "decode"):
        s = sub.add_parser(name)
        s.add_argument("input", type=Path)
        s.add_argument("-m", "--model", type=Path, required=True)
        s.add_argument("-o", "--output", type=Path)
    a = p.parse_args()
    model = load_model(a.model)
    if a.cmd == "encode":
        blob = encode(model, load_image(a.input))
        out = a.output or a.input.with_suffix(".ncae")
        out.write_bytes(blob)
        print(f"{a.input} ({a.input.stat().st_size} B) -> {out} ({len(blob)} B)")
    else:
        from PIL import Image

        img = decode(model, a.input.read_bytes())
        arr = (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        out = a.output or a.input.with_suffix(".png")
        Image.fromarray(arr).save(out)
        print(f"{a.input} -> {out}")


if __name__ == "__main__":
    main()
