"""Classical baselines behind one interface: ``compress(x, eps) -> bytes`` and back."""
from __future__ import annotations

import numpy as np
import zstandard as zstd


def zstd_lossless(x: np.ndarray, eps: float | None = None) -> tuple[bytes, np.ndarray]:
    blob = zstd.ZstdCompressor(level=19).compress(np.ascontiguousarray(x, np.float32).tobytes())
    out = np.frombuffer(zstd.ZstdDecompressor().decompress(blob), np.float32).reshape(x.shape)
    return blob, out


def sz3(x: np.ndarray, eps: float) -> tuple[bytes, np.ndarray]:
    from pysz import sz, szConfig, szErrorBoundMode

    cfg = szConfig()
    cfg.errorBoundMode = szErrorBoundMode.ABS
    cfg.absErrorBound = float(eps)
    data = np.ascontiguousarray(x, np.float32)
    cmp, _ = sz.compress(data, cfg)
    out, _ = sz.decompress(cmp, np.float32, data.shape)
    return bytes(cmp), np.asarray(out).reshape(x.shape)


def zfp(x: np.ndarray, eps: float) -> tuple[bytes, np.ndarray]:
    import zfpy

    data = np.ascontiguousarray(x, np.float32)
    blob = zfpy.compress_numpy(data, tolerance=float(eps))
    return blob, zfpy.decompress_numpy(blob).reshape(x.shape)


BASELINES = {"zstd": zstd_lossless, "sz3": sz3, "zfp": zfp}
