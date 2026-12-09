"""End-to-end codec: learned transform + entropy coding + error-bound layer."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .guarantee import decode_residual, encode_residual
from .model import FieldHyperprior

MAGIC = b"SCZ1"
_ALIGN = 64


def _pack(chunks: list[bytes]) -> bytes:
    return b"".join(struct.pack("<Q", len(c)) + c for c in chunks)


def _unpack(blob: bytes) -> list[bytes]:
    out, i = [], 0
    while i < len(blob):
        (n,) = struct.unpack_from("<Q", blob, i)
        i += 8
        out.append(blob[i:i + n])
        i += n
    return out


class Codec:
    """Compress 2D or 3D float arrays; 3D arrays are coded slice by slice."""

    def __init__(self, model: FieldHyperprior):
        self.model = model.eval()
        self.model.update(force=True)

    # ---- persistence -------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "Codec":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = FieldHyperprior(**ckpt["hparams"])
        model.load_state_dict(ckpt["state_dict"])
        return cls(model)

    def save(self, path: str | Path) -> None:
        torch.save({"hparams": self.model.hparams, "state_dict": self.model.state_dict()}, path)

    # ---- 2D core -----------------------------------------------------
    def _pad(self, s: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        h, w = s.shape
        ph, pw = (-h) % _ALIGN, (-w) % _ALIGN
        t = torch.from_numpy(np.ascontiguousarray(s, dtype=np.float32))[None, None]
        if ph or pw:
            t = F.pad(t, (0, pw, 0, ph), mode="replicate")
        return t, (h, w)

    @torch.no_grad()
    def _encode_slice(self, s: np.ndarray, mu: float, sigma: float):
        t, (h, w) = self._pad((s - mu) / sigma)
        enc = self.model.compress(t)
        y_s, z_s = enc["strings"][0][0], enc["strings"][1][0]
        shape = list(enc["shape"])
        x_hat = self._decode_strings(y_s, z_s, shape, h, w, mu, sigma)
        return y_s, z_s, shape, x_hat

    @torch.no_grad()
    def _decode_strings(self, y_s, z_s, shape, h, w, mu, sigma) -> np.ndarray:
        out = self.model.decompress([[y_s], [z_s]], shape)["x_hat"]
        return out[0, 0, :h, :w].numpy().astype(np.float64) * sigma + mu

    # ---- public API --------------------------------------------------
    def compress(self, x: np.ndarray, eps: float | None = None) -> bytes:
        """Compress ``x``. With ``eps`` set, ``max|x - decompress(...)| <= eps``."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim not in (2, 3):
            raise ValueError("expected a 2D or 3D array")
        slices = x[None] if x.ndim == 2 else x
        mu, sigma = float(x.mean()), float(x.std()) or 1.0
        chunks, shapes, recon = [], [], []
        for s in slices:
            y_s, z_s, shp, x_hat = self._encode_slice(s, mu, sigma)
            chunks += [y_s, z_s]
            shapes.append(shp)
            recon.append(x_hat)
        header = {"shape": list(x.shape), "mu": mu, "sigma": sigma,
                  "latent_shapes": shapes, "eps": eps}
        if eps is not None:
            chunks.append(encode_residual(x, np.stack(recon).reshape(x.shape), eps))
        hb = json.dumps(header).encode()
        return MAGIC + struct.pack("<I", len(hb)) + hb + _pack(chunks)

    def decompress(self, blob: bytes) -> np.ndarray:
        if blob[:4] != MAGIC:
            raise ValueError("not a sciencodec stream")
        (n,) = struct.unpack_from("<I", blob, 4)
        header = json.loads(blob[8:8 + n])
        chunks = _unpack(blob[8 + n:])
        shape = tuple(header["shape"])
        h, w = shape[-2:]
        recon = [
            self._decode_strings(chunks[2 * i], chunks[2 * i + 1], shp, h, w,
                                 header["mu"], header["sigma"])
            for i, shp in enumerate(header["latent_shapes"])
        ]
        x_hat = np.stack(recon).reshape(shape)
        if header["eps"] is None:
            return x_hat.astype(np.float32)
        return decode_residual(chunks[-1], x_hat, header["eps"])
