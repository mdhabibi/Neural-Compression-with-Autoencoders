"""Lossless compression of photon-counting detector frames.

Diffraction frames from X-ray free-electron lasers are sparse photon counts:
most pixels are 0, and photons land where the sample scatters (rings, speckle).
Generic compressors (gzip, zstd) do not know that. This coder does:

1. A *photon model* gives, for every pixel, the expected share p_i of a frame's
   photons. The default model is the mean pattern of training frames.
2. For a frame with N photons, each pixel count k_i is treated as
   Poisson(lambda_i = N * p_i).
3. Every pixel's "zero or not" is arithmetic-coded with
   P(k > 0) = 1 - exp(-lambda_i); every non-zero count is coded with the
   Poisson distribution conditioned on k >= 1 (counts above KMAX are escaped).

The scheme is lossless: decoding returns the exact uint16 frame.
"""
from __future__ import annotations

import struct

import numpy as np

KMAX = 32          # counts 1..KMAX-1 coded directly; >= KMAX escaped
P_MIN = 1e-7       # probability floor so every symbol stays codable
MAGIC = b"NCPH"


def fit_model(frames: np.ndarray, mask: np.ndarray | None = None, prior: float = 0.5) -> np.ndarray:
    """Expected photon share per pixel from training frames (float32, sums to 1).

    ``prior`` adds pseudo-photons spread evenly, so pixels never seen lit in
    training still get a small, non-zero probability.
    """
    s = frames.astype(np.float64).sum(0)
    s += prior * s.sum() / s.size
    if mask is not None:
        s = np.where(mask, s, s.min())
    return (s / s.sum()).astype(np.float32)


def pack_model(p: np.ndarray) -> bytes:
    """Model -> bytes: log-probabilities quantised to 1/16 bit steps, zstd-compressed.

    Encoder and decoder must use the *unpacked* model so that both sides see
    identical probabilities; call ``unpack_model(pack_model(p))`` before coding.
    """
    import zstandard as zs

    q = np.clip(np.round(-np.log2(p.astype(np.float64)) * 16), 0, 65535).astype(np.uint16)
    head = np.asarray(p.shape, np.uint32)
    return struct.pack("<B", p.ndim) + head.tobytes() + zs.ZstdCompressor(level=19).compress(q.tobytes())


def unpack_model(blob: bytes) -> np.ndarray:
    import zstandard as zs

    ndim = blob[0]
    shape = tuple(np.frombuffer(blob, np.uint32, ndim, 1))
    q = np.frombuffer(zs.ZstdDecompressor().decompress(blob[1 + 4 * ndim:]), np.uint16).reshape(shape)
    p = np.exp2(-q.astype(np.float64) / 16)
    return (p / p.sum()).astype(np.float32)


def _probabilities(p: np.ndarray, n: int):
    lam = np.maximum(n * p.astype(np.float64).ravel(), 1e-12)
    p_nonzero = np.clip(-np.expm1(-lam), P_MIN, 1 - P_MIN)
    return lam, p_nonzero


def _count_table(lam: np.ndarray) -> np.ndarray:
    """P(k = 1..KMAX-1, escape) given k >= 1, one row per pixel (float64)."""
    k = np.arange(1, KMAX, dtype=np.float64)
    from scipy.special import gammaln

    logp = k[None] * np.log(lam[:, None]) - lam[:, None] - gammaln(k + 1)[None]
    pk = np.exp(logp) / (-np.expm1(-lam))[:, None]
    esc = np.clip(1 - pk.sum(1), 0, None)
    t = np.concatenate([pk, esc[:, None]], 1)
    t = np.maximum(t, P_MIN)
    return t / t.sum(1, keepdims=True)


def encode(frame: np.ndarray, p: np.ndarray) -> bytes:
    import constriction as cs

    flat = frame.ravel().astype(np.int64)
    n = int(flat.sum())
    lam, p_nz = _probabilities(p, n)
    nzi = np.flatnonzero(flat)
    counts = flat[nzi]
    sym = np.minimum(counts, KMAX) - 1                      # 0..KMAX-1 (last = escape)
    esc = counts[counts >= KMAX]
    coder = cs.stream.stack.AnsCoder()                       # stack: encode in reverse
    if len(esc):
        coder.encode_reverse(esc.astype(np.int32), cs.stream.model.Uniform(1 << 16))
    if len(nzi):
        coder.encode_reverse(sym.astype(np.int32), cs.stream.model.Categorical(perfect=False),
                             _count_table(lam[nzi]))
    coder.encode_reverse((flat > 0).astype(np.int32), cs.stream.model.Bernoulli(perfect=False),
                         p_nz)
    words = coder.get_compressed()
    shape = np.asarray(frame.shape, np.uint32).tobytes()
    return (MAGIC + struct.pack("<IIB", n, len(esc), frame.ndim) + shape + words.tobytes())


def decode(blob: bytes, p: np.ndarray) -> np.ndarray:
    import constriction as cs

    if blob[:4] != MAGIC:
        raise ValueError("not an NCPH stream")
    n, n_esc, ndim = struct.unpack_from("<IIB", blob, 4)
    off = 4 + 9
    shape = tuple(np.frombuffer(blob, np.uint32, ndim, off))
    off += 4 * ndim
    words = np.frombuffer(blob[off:], np.uint32)
    lam, p_nz = _probabilities(p, n)
    coder = cs.stream.stack.AnsCoder(words)
    nz = coder.decode(cs.stream.model.Bernoulli(perfect=False), p_nz).astype(bool)
    nzi = np.flatnonzero(nz)
    out = np.zeros(lam.size, np.int64)
    if len(nzi):
        sym = coder.decode(cs.stream.model.Categorical(perfect=False), _count_table(lam[nzi]))
        counts = sym.astype(np.int64) + 1
        esc_pos = np.flatnonzero(counts >= KMAX)
        if len(esc_pos):
            counts[esc_pos] = coder.decode(cs.stream.model.Uniform(1 << 16), len(esc_pos))
        out[nzi] = counts
    return out.reshape(shape).astype(np.uint16)
