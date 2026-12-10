"""Rate-aware learned image codecs (v2).

v1 trained an autoencoder for reconstruction quality only and packed its latent
with zlib. Here the latent is quantised during training (additive uniform noise),
its probability is modelled by a learned entropy model, and the loss trades
distortion against the actual bit count:

    L = lambda * 255^2 * MSE + bits_per_pixel

The default architecture is the mean-scale hyperprior (Minnen et al., 2018):
GDN convolutional transforms plus a hyper-network that predicts each latent's
mean and scale. It has no autoregressive context model, so decoding is parallel
and fast, which suits streaming. Architectures are the CompressAI reference
implementations, so trained models are directly comparable with the CompressAI
model zoo and published rate-distortion results.
"""
from __future__ import annotations

import json
import math
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHITECTURES = {
    # name: (CompressAI class name, downsampling factor, autoregressive)
    "bmshj2018-hyperprior": ("ScaleHyperprior", 64, False),
    "mbt2018-mean": ("MeanScaleHyperprior", 64, False),
    "cheng2020-anchor": ("Cheng2020Anchor", 64, True),
}

# CompressAI's MSE training lambdas for quality levels 1-8.
LAMBDAS = {1: 0.0018, 2: 0.0035, 3: 0.0067, 4: 0.0130,
           5: 0.0250, 6: 0.0483, 7: 0.0932, 8: 0.1800}

MAGIC = b"NCL2"


def build_model(arch: str = "mbt2018-mean", N: int = 128, M: int = 192) -> nn.Module:
    import compressai.models as cm

    cls_name, _, _ = ARCHITECTURES[arch]
    cls = getattr(cm, cls_name)
    model = cls(N=N) if arch == "cheng2020-anchor" else cls(N=N, M=M)
    model.config = {"kind": "learned", "arch": arch, "N": N, "M": M}
    return model


def rd_loss(out: dict, x: torch.Tensor, lmbda: float) -> dict:
    n, _, h, w = x.shape
    bpp = sum(torch.log(p).sum() for p in out["likelihoods"].values()) / (-math.log(2) * n * h * w)
    mse = F.mse_loss(out["x_hat"].clamp(0, 1), x)
    return {"loss": lmbda * 255 ** 2 * mse + bpp, "bpp": bpp, "mse": mse}


def split_parameters(model: nn.Module):
    """Main parameters vs the entropy bottleneck's quantiles (own optimiser)."""
    main, aux = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (aux if name.endswith(".quantiles") else main).append(p)
    return main, aux


def _pack(chunks: list[bytes]) -> bytes:
    return b"".join(struct.pack("<I", len(c)) + c for c in chunks)


def _unpack(blob: bytes) -> list[bytes]:
    out, i = [], 0
    while i < len(blob):
        (n,) = struct.unpack_from("<I", blob, i)
        out.append(blob[i + 4:i + 4 + n])
        i += 4 + n
    return out


def factor(model: nn.Module) -> int:
    return ARCHITECTURES.get(model.config["arch"], (None, 64, None))[1]


@torch.no_grad()
def encode(model: nn.Module, img: torch.Tensor) -> bytes:
    """img: (3, H, W) in [0, 1] -> real entropy-coded bitstream."""
    _, h, w = img.shape
    f = factor(model)
    x = F.pad(img[None], (0, (-w) % f, 0, (-h) % f), mode="replicate")
    enc = model.compress(x)
    strings = [s[0] for s in enc["strings"]]
    header = json.dumps({"h": h, "w": w, "shape": list(enc["shape"])}).encode()
    return MAGIC + struct.pack("<I", len(header)) + header + _pack(strings)


@torch.no_grad()
def decode(model: nn.Module, blob: bytes) -> torch.Tensor:
    if blob[:4] != MAGIC:
        raise ValueError("not an NCL2 stream")
    (n,) = struct.unpack_from("<I", blob, 4)
    hdr = json.loads(blob[8:8 + n])
    strings = [[s] for s in _unpack(blob[8 + n:])]
    out = model.decompress(strings, hdr["shape"])["x_hat"]
    return out[0, :, :hdr["h"], :hdr["w"]].clamp(0, 1)


def load_pretrained(name: str, quality: int) -> nn.Module:
    """A CompressAI model-zoo model (downloads weights on first use)."""
    from compressai.zoo import image_models

    model = image_models[name](quality=quality, metric="mse", pretrained=True).eval()
    model.config = {"kind": "learned", "arch": name, "pretrained": True, "quality": quality}
    return model
