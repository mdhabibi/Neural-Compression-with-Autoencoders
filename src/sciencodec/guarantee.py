"""Error-bound layer: turns any lossy reconstruction into a guaranteed one.

Given the original ``x``, a reconstruction ``x_hat`` and an absolute bound
``eps``, the residual is quantised with bin width ``2*eps`` (so every value is
within ``eps`` after correction) and entropy-coded with zstd. Values that still
violate the bound after the float32 cast are stored verbatim as exceptions, so
``max|x - decoded| <= eps`` holds exactly.
"""
from __future__ import annotations

import io

import numpy as np
import zstandard as zstd


def _zigzag(q: np.ndarray) -> np.ndarray:
    return np.where(q >= 0, 2 * q, -2 * q - 1).astype(np.uint64)


def _unzigzag(u: np.ndarray) -> np.ndarray:
    u = u.astype(np.int64)
    return np.where(u % 2 == 0, u // 2, -(u + 1) // 2)


def _smallest_uint(u: np.ndarray) -> np.dtype:
    m = int(u.max()) if u.size else 0
    for dt in (np.uint8, np.uint16, np.uint32):
        if m <= np.iinfo(dt).max:
            return np.dtype(dt)
    return np.dtype(np.uint64)


def encode_residual(x: np.ndarray, x_hat: np.ndarray, eps: float, level: int = 19) -> bytes:
    x = x.astype(np.float32)
    step = 2.0 * eps
    q = np.rint((x.astype(np.float64) - x_hat.astype(np.float64)) / step).astype(np.int64)
    recon = (x_hat.astype(np.float64) + q * step).astype(np.float32)
    bad = np.flatnonzero(np.abs(x.astype(np.float64) - recon.astype(np.float64)).ravel() > eps)

    u = _zigzag(q.ravel())
    dt = _smallest_uint(u)
    buf = io.BytesIO()
    np.save(buf, np.array([dt.itemsize, bad.size], dtype=np.int64))
    np.save(buf, u.astype(dt))
    np.save(buf, bad.astype(np.int64))
    np.save(buf, x.ravel()[bad])
    return zstd.ZstdCompressor(level=level).compress(buf.getvalue())


def decode_residual(blob: bytes, x_hat: np.ndarray, eps: float) -> np.ndarray:
    buf = io.BytesIO(zstd.ZstdDecompressor().decompress(blob))
    np.load(buf)  # [itemsize, n_exceptions]; kept for format inspection
    u = np.load(buf)
    bad = np.load(buf)
    vals = np.load(buf)
    q = _unzigzag(u).reshape(x_hat.shape)
    out = (x_hat.astype(np.float64) + q * (2.0 * eps)).astype(np.float32)
    flat = out.ravel()
    flat[bad] = vals
    return flat.reshape(x_hat.shape)
