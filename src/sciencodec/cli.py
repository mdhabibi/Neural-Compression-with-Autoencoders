"""Command-line interface: ``sciencodec compress`` / ``sciencodec decompress``."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .codec import Codec


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sciencodec")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compress", help="compress a .npy array")
    c.add_argument("input", type=Path)
    c.add_argument("-o", "--output", type=Path)
    c.add_argument("-m", "--model", type=Path, required=True)
    g = c.add_mutually_exclusive_group()
    g.add_argument("-e", "--abs-error", type=float, help="absolute error bound")
    g.add_argument("-r", "--rel-error", type=float, help="error bound relative to value range")
    d = sub.add_parser("decompress", help="decompress to .npy")
    d.add_argument("input", type=Path)
    d.add_argument("-o", "--output", type=Path)
    d.add_argument("-m", "--model", type=Path, required=True)
    a = p.parse_args(argv)

    codec = Codec.load(a.model)
    if a.cmd == "compress":
        x = np.load(a.input)
        eps = a.abs_error
        if a.rel_error is not None:
            eps = a.rel_error * float(x.max() - x.min())
        blob = codec.compress(x, eps)
        out = a.output or a.input.with_suffix(".scz")
        out.write_bytes(blob)
        print(f"{a.input} -> {out}  ratio {np.asarray(x, np.float32).nbytes / len(blob):.2f}")
    else:
        x = codec.decompress(a.input.read_bytes())
        out = a.output or a.input.with_suffix(".npy")
        np.save(out, x)
        print(f"{a.input} -> {out}  shape {x.shape}")


if __name__ == "__main__":
    main()
