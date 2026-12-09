"""Rate-distortion benchmark of the learned codec against classical compressors."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .baselines import BASELINES
from .codec import Codec


def psnr(x: np.ndarray, y: np.ndarray) -> float:
    mse = float(np.mean((x.astype(np.float64) - y) ** 2))
    rng = float(x.max() - x.min())
    return float("inf") if mse == 0 else 20 * np.log10(rng) - 10 * np.log10(mse)


def _row(name, eps, x, blob, out, t):
    return {
        "method": name, "rel_eps": eps, "ratio": x.nbytes / len(blob),
        "bits_per_value": 8 * len(blob) / x.size, "psnr": psnr(x, out),
        "max_err": float(np.abs(x.astype(np.float64) - out).max()), "seconds": t,
    }


def run(x: np.ndarray, codec: Codec | None, rel_bounds: list[float],
        methods: list[str]) -> list[dict]:
    rows, vrange = [], float(x.max() - x.min())
    for rel in rel_bounds:
        eps = rel * vrange
        for m in methods:
            t0 = time.perf_counter()
            if m == "learned":
                if codec is None:
                    continue
                blob = codec.compress(x, eps)
                out = codec.decompress(blob)
            else:
                blob, out = BASELINES[m](x, eps)
            rows.append(_row(m, rel, x, blob, out, time.perf_counter() - t0))
            assert rows[-1]["max_err"] <= eps * (1 + 1e-6) or m == "zstd", rows[-1]
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help=".npy file")
    p.add_argument("--model", type=Path)
    p.add_argument("--bounds", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4])
    p.add_argument("--methods", nargs="+", default=["learned", "sz3", "zfp", "zstd"])
    p.add_argument("--out", type=Path, default=Path("results/bench.json"))
    a = p.parse_args()
    x = np.load(a.input).astype(np.float32)
    codec = Codec.load(a.model) if a.model else None
    rows = run(x, codec, a.bounds, a.methods)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['method']:8s} rel_eps={r['rel_eps']:.0e}  ratio={r['ratio']:7.2f}  "
              f"bpv={r['bits_per_value']:6.3f}  psnr={r['psnr']:6.2f}  max_err={r['max_err']:.3e}")


if __name__ == "__main__":
    main()
