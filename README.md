# sciencodec

**Error-bounded learned compression for scientific floating-point data, in PyTorch.**

Simulations and detectors produce far more floating-point data than can be stored.
Lossy compression helps only when scientists can trust it, so `sciencodec` pairs a
learned codec with a hard guarantee: for any absolute bound `ε`,

```
max |x − decompress(compress(x, ε))| ≤ ε
```

The guarantee is enforced and tested, not hoped for.

## How it works

```
x ──► normalise ──► analysis transform g_a ──► quantise ──► entropy code (hyperprior) ──┐
                                                                                        │ bitstream
x̂ ◄── synthesis transform g_s ◄── decode ◄───────────────────────────────────────────────┘
r = x − x̂ ──► quantise with bin 2ε ──► zstd  (+ verbatim exceptions after float32 cast)
```

1. **Learned transform**: a single-channel scale-hyperprior model (Ballé et al., 2018)
   built on [CompressAI](https://github.com/InterDigitalInc/CompressAI), trained on the
   rate–distortion objective `λ·MSE + bits`.
2. **Error-bound layer**: the residual between the data and the learned reconstruction
   is quantised so every value lands within `ε`. Any value the float32 cast pushes over
   the bound is stored exactly. The learned stage does the heavy lifting, and this
   layer makes the result safe to use.
3. **Benchmarks**: the same interface wraps SZ3, ZFP and zstd, so all methods are
   compared on bits per value, PSNR and maximum error at identical bounds.

## Install

```bash
pip install -e ".[baselines,dev]"   # torch, compressai, zstandard, pysz, zfpy, pytest
pytest
```

## Usage

```bash
# train (synthetic fields by default, or SDRBench raw files)
python -m sciencodec.train --steps 1500 --out checkpoints/hyperprior.pt
python -m sciencodec.train --data data/nyx/*.f32 --shape 512 512 512 --out checkpoints/nyx.pt

# compress / decompress with a guaranteed bound (1e-3 of the value range)
sciencodec compress field.npy -m checkpoints/hyperprior.pt -r 1e-3
sciencodec decompress field.scz -m checkpoints/hyperprior.pt

# rate–distortion benchmark against SZ3, ZFP, zstd
python -m sciencodec.bench field.npy --model checkpoints/hyperprior.pt
```

```python
from sciencodec import Codec
codec = Codec.load("checkpoints/hyperprior.pt")
blob = codec.compress(x, eps=1e-3)
y = codec.decompress(blob)          # max|x - y| <= 1e-3
```

## Status

Phase 1, the working pipeline, is done:

- learned codec, error-bound layer, container format, CLI and benchmark
- tests for round trips, non-aligned shapes, 3D volumes, heavy-tailed fields, and the bound itself

The first comparison uses a 512×512 synthetic Gaussian random field (slope −3) and a
model trained for 1,500 steps on CPU. It is a development check, not a result:

| rel. bound | learned ratio | SZ3 ratio | ZFP ratio | zstd (lossless) |
|---|---|---|---|---|
| 1e-2 | 8.7 | 17.0 | 5.1 | 1.1 |
| 1e-3 | 3.8 | 6.3 | 3.1 | 1.1 |
| 1e-4 | 2.6 | 3.8 | 2.4 | 1.1 |

At equal guaranteed error, the learned codec beats ZFP but loses to SZ3 by about 1.5–2×.
The residual stage is the bottleneck: it currently codes integers with plain zstd,
while SZ3 uses prediction plus Huffman coding.

## Roadmap

- [ ] Real data: SDRBench (NYX, Hurricane Isabel) and AstroCompress
- [ ] Context-modelled residual coding, and training with λ matched to the target bound
- [ ] 3D model for volumetric fields
- [ ] Cross-platform determinism of the decoder, which the bound depends on
- [ ] Web demo

## Autoencoder image compression (`neural_compression`)

A PyTorch port of the original DataCompressNet autoencoders, plus a
high-resolution version for storing and streaming images as compact codes.

- `EMNISTAutoencoder(variant=1..4)`: the original Keras models 01-04, layer for
  layer (494,112 encoder / 543,489 decoder parameters, matching the Keras summaries).
- `ConvAutoencoder`: the same design with a convolutional bottleneck, so it works
  on images of any size. `stages` sets the downsampling (2^stages per side) and
  `latent_channels` sets the code depth.

```bash
# original models on EMNIST (folder with emnist-balanced-*.gz)
python -m neural_compression.train emnist --root data/emnist --variant 1

# high-resolution model on a folder of PNGs (e.g. DIV2K)
python -m neural_compression.train images --folder data/DIV2K_valid_HR --stages 4 --latent-channels 8

# store / stream
ncae encode photo.png -m checkpoints/conv_s4_c8.pt     # -> photo.ncae
ncae decode photo.ncae -m checkpoints/conv_s4_c8.pt    # -> photo.png
```

Training uses CUDA or Apple Silicon (MPS) when available.

### Is it better than JPEG?

`ncae-compare` encodes each image with the model, then finds, for JPEG, WebP
and AVIF, the highest quality that fits in the same number of bytes, and reports
size, bits per pixel, PSNR and SSIM. It also saves a centre crop of
original | autoencoder | codecs side by side.

```bash
# the 20% of DIV2K images the training script held out
ncae-compare data/DIV2K_valid_HR --held-out 0.2 -m checkpoints/conv_s4_c8.pt
```

### Experiment tracking (MLflow)

With `pip install -e ".[tracking]"`, every training run is logged to MLflow:
parameters, per-epoch train/validation loss, PSNR and learning rate, plus the
best checkpoint and loss history as artifacts. Runs go to a local SQLite store
(`mlflow.db`, artifacts in `mlruns/`), one experiment per task
(`autoencoder-emnist`, `autoencoder-images`).

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db   # then open http://127.0.0.1:5000
```

Use `--experiment NAME` or `--tracking-uri URI` to log elsewhere (for example a
shared MLflow server), or `--no-mlflow` to turn tracking off.

## History

[`legacy-keras-emnist/`](legacy-keras-emnist/README.md) holds the original 2023 project (DataCompressNet): Keras
convolutional autoencoders on EMNIST. It is kept for reference.

## License

MIT
