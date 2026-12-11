# Neural Compression with Autoencoders

Convolutional autoencoders that compress images into a small latent code and
reconstruct them, implemented in PyTorch with MLflow experiment tracking.

The project has two parts:

1. **EMNIST autoencoders**: a PyTorch port of the original DataCompressNet
   models (2023, Keras), with the same four decoder variants.
2. **High-resolution autoencoder**: the same design with a convolutional
   bottleneck, so it works on photos of any size, plus tools to store and
   stream images as latent codes and to benchmark them against JPEG, WebP and AVIF.

![Rate-distortion: v2 matches AVIF and clearly beats WebP and JPEG](docs/figures/rate_distortion.png)

## Design

![v1 architectures](docs/figures/architecture_v1.png)

- **Encoder**: strided `Conv2d` layers instead of max pooling, so the network
  learns how to downsample and keeps more spatial detail.
- **Decoder**: `ConvTranspose2d` layers instead of fixed upsampling, for
  learnable upsampling and fewer artifacts.
- **Output**: sigmoid, trained with MSE; evaluated with MSE, PSNR and SSIM.

The EMNIST models compress a 28x28 image (784 values) to 32 numbers through a
dense bottleneck. The four variants differ only in which decoder layer carries
the stride-2 upsampling (model04: 1st, model03: 2nd, model01: 3rd, model02: 4th).
Parameter counts match the original Keras models exactly (encoder 494,112,
decoder 543,489).

The high-resolution model replaces the dense bottleneck, which ties a model to
one input size, with a convolutional one: `stages` halvings of resolution and
`latent_channels` code channels. The default (4 stages, 8 channels) turns a
3-channel image into a code 48x smaller before entropy coding.

## Results

### EMNIST: original Keras models vs PyTorch port

![EMNIST results and the bottleneck collapse fixed by warmup](docs/figures/emnist_results.png)

Best validation MSE over 15 epochs (EMNIST-Balanced test set, lower is better):

| Model | Upsampling at | Keras (2023) | PyTorch |
|---|---|---|---|
| model01 | 3rd layer | 0.0040 | 0.0037 |
| model02 | 4th layer | 0.0111 | 0.0042 |
| model03 | 2nd layer | 0.0041 | **0.0036** |
| model04 | 1st layer | 0.0053 | 0.0048 |

Single runs per model, so differences of a few percent are within run-to-run
noise. Model02's original score most likely came from a partially collapsed
bottleneck (see *Training notes*); with a learning-rate warmup it performs like
the others. Upsampling at the first decoder layer (model04) remains the weakest
choice.

### High-resolution photos: autoencoder vs standard codecs

Trained on 80 DIV2K validation photos (2K resolution) and evaluated on the 20
held out. Each codec is set to the highest quality that fits in the
autoencoder's file size (about 70 kB, roughly 120x smaller than raw):

| | bits/pixel | PSNR | SSIM |
|---|---|---|---|
| Autoencoder (v1) | 0.186 | 25.8 dB | 0.720 |
| WebP | 0.195 | 28.6 dB | 0.798 |
| AVIF | 0.178 | 29.8 dB | 0.841 |

At the same size the autoencoder beats JPEG by about 2 dB PSNR (3 test images),
but loses to WebP and AVIF on all 20 images. The reason is the training
objective: the model is trained only for reconstruction quality, and its latent
is quantised to 8 bits and packed with zlib. Modern codecs, and modern learned
codecs, optimise quality and bit count together with an entropy model. Making
the autoencoder rate-aware is the next step (v2).

## v2: rate-aware learned codec

![v2 architecture: mean-scale hyperprior](docs/figures/architecture_v2.png)

v1 is trained for reconstruction quality only, and its latent is packed with
zlib, so it cannot control file size. v2 makes the autoencoder rate-aware:

- **Quantisation-aware training**: additive uniform noise on the latent during
  training, rounding at inference.
- **Learned entropy model**: a hyper-network predicts the mean and scale of each
  latent element (mean-scale hyperprior, Minnen et al. 2018), and the latent is
  written as a real arithmetic-coded bitstream.
- **Rate-distortion loss**: `lambda * 255^2 * MSE + bits_per_pixel`, with one
  model per quality level (CompressAI's lambdas), giving a rate-distortion curve
  rather than a single point.
- **GDN** nonlinearities instead of ReLU, and no autoregressive context model,
  so decoding is parallel and suitable for streaming.

Architectures are the CompressAI reference implementations (`mbt2018-mean` by
default; `bmshj2018-hyperprior` and `cheng2020-anchor` also available), so the
models are comparable with the CompressAI model zoo and published results.

```bash
# train quality levels 1-4 (one model each), logged to MLflow experiment "learned-codec"
ncae-train-learned --folder data/DIV2K_valid_HR --qualities 1 2 3 4

# same encode/decode and benchmark commands as v1
ncae encode photo.png -m checkpoints/mbt2018-mean_q3.pt
ncae-compare data/DIV2K_valid_HR --held-out 0.2 -m checkpoints/mbt2018-mean_q3.pt

# reference: the CompressAI pretrained model at the same quality
ncae-compare data/DIV2K_valid_HR --held-out 0.2 --pretrained mbt2018-mean:3
```

### v2 results

![Visual comparison at equal file size](docs/figures/visual_comparison.png)

![v2 training curves](docs/figures/training_curves.png)

Same 20 held-out DIV2K photos as v1. In each comparison every codec is set to
the highest quality that fits in the learned codec's file size, so rows within a
block are at equal size.

**Quality 2 (about 0.19 bits per pixel, roughly 120x smaller than raw)**

| | Training data | bits/pixel | PSNR | SSIM |
|---|---|---|---|---|
| v1 autoencoder | 80 DIV2K photos | 0.186 | 25.8 dB | 0.720 |
| **v2, mbt2018-mean q2 (this repo)** | 80 DIV2K photos | 0.196 | 29.8 dB | 0.839 |
| AVIF | | 0.188 | 29.7 dB | 0.849 |
| WebP | | 0.188 | 28.3 dB | 0.795 |
| JPEG | | 0.193 | 23.1 dB | 0.641 |

**Quality 3 (about 0.3 bits per pixel)**

| | bits/pixel | PSNR | SSIM |
|---|---|---|---|
| **v2, mbt2018-mean q3 (this repo)** | 0.298 | 31.4 dB | 0.878 |
| AVIF | 0.287 | 31.3 dB | 0.885 |
| WebP | 0.294 | 29.9 dB | 0.848 |
| JPEG | 0.292 | 26.2 dB | 0.755 |

**Reference:** the CompressAI pretrained `mbt2018-mean` at quality 2, the same
architecture trained on Vimeo-90K, reaches 30.3 dB / 0.847 SSIM at 0.177 bits per
pixel, about 1 dB above AVIF at equal size (29.3 dB, 0.171 bits per pixel).

- v2 improves on v1 by 4.0 dB PSNR at about the same size.
- At both rates v2 is on par with AVIF: slightly higher PSNR (+0.05 and
  +0.12 dB), slightly lower SSIM (about -0.01), about 4% more bits. It is
  clearly ahead of WebP and JPEG.
- The same architecture trained on a large dataset beats AVIF by about 1 dB, so
  the remaining gap is training data and training time, not design: v2 was
  trained on 80 photos for 100 epochs per quality level on a laptop (Apple
  M-series GPU, about 8 hours per level).

## Experimental: lossless compression of X-ray detector frames

Single-particle diffraction frames from X-ray free-electron lasers are sparse
photon counts: in the CXIDB entry 156 data (PR772 virus, LCLS, pnCCD detector,
4 x 512 x 512 pixels) over 99% of pixels are 0 and a frame holds about 8,000
photons. Lossy image codecs are the wrong tool here: they can only save bits by
moving or dropping photons, which are the measurement.

`neural_compression.photon` is a **lossless** coder that uses physics instead:
a model of where photons land (the mean pattern of calibration frames) gives
every pixel a Poisson photon rate, and the frame is arithmetic-coded under that
model. Decoding is bit-exact.

| Held-out frames | Model fitted on | bits/pixel | vs zstd-19 (sparse) |
|---|---|---|---|
| amo11416, 102 frames | same run | 0.0430 | **27% smaller** (zstd: 0.0590) |
| amo87215, 100 frames | first half of the same run | 0.0646 | **21% smaller** (zstd: 0.0816) |
| amo87215, 100 frames | a different experiment | 0.0961 | 18% larger |

Model size (about 180 kB per run) is included. The model must be calibrated on
the run it compresses: a pattern from another experiment is worse than zstd.
Throughput is about 50 MB/s per core in this unoptimised Python version.

## Usage

```bash
pip install -e ".[tracking,dev]"
pytest
```

### Train

```bash
# EMNIST (folder with the emnist-balanced-*.gz files)
python -m neural_compression.train emnist --root data/gzip --variant 1

# High-resolution model (folder of PNGs, e.g. DIV2K)
python -m neural_compression.train images --folder data/DIV2K_valid_HR
```

Training uses CUDA or Apple Silicon (MPS) when available.

### Store and stream images

```bash
ncae encode photo.png  -m checkpoints/conv_s4_c8.pt   # -> photo.ncae
ncae decode photo.ncae -m checkpoints/conv_s4_c8.pt   # -> photo.png
```

### Benchmark against JPEG, WebP and AVIF

```bash
ncae-compare data/DIV2K_valid_HR --held-out 0.2 -m checkpoints/conv_s4_c8.pt
```

Writes `results/compare.json` and side-by-side crops
(original | autoencoder | codecs) to `results/compare/`.

### Experiment tracking (MLflow)

Every training run logs its parameters, per-epoch train/validation loss, PSNR
and learning rate, plus the best checkpoint and loss history. Runs go to a local
SQLite store (`mlflow.db`, artifacts in `mlruns/`).

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # http://127.0.0.1:5001
```

On macOS, port 5000 is taken by AirPlay Receiver, hence `--port 5001`. Use
`--experiment`, `--tracking-uri` or `--no-mlflow` to change where runs go.

## Training notes

- **Bottleneck collapse.** The EMNIST models' `Dense(32) + ReLU` bottleneck can
  die within the first ~100 steps at learning rate 1e-3: all 32 units output
  zero and the model produces blank images. A 500-step linear learning-rate
  warmup (`--warmup-steps`, on by default) prevents this.
- **Initialisation** matches Keras defaults (Glorot-uniform weights, zero biases).
- **Validation** for the high-resolution model uses fixed crops from held-out
  photos, so scores are comparable across epochs.

## Figures

All figures are generated from measured results in `docs/results.json` and the
crops written by `ncae-compare`:

```bash
pip install -e ".[docs]"
python scripts/make_figures.py
```

## Repository layout

```
src/neural_compression/   models, data, training, codec, comparison, tracking
                          learned.py / train_learned.py: v2 rate-aware codec
tests/                    unit tests (pytest)
scripts/make_figures.py   README figures from docs/results.json
docs/                     figures and the measured results they are drawn from
legacy-keras-emnist/      the original 2023 Keras project, kept for reference
```

The `sciencodec` branch holds a separate experiment on error-bounded
compression of scientific simulation data.

## Acknowledgments

- Dr. Peter Steinbach (Helmholtz AI) for proposing the topic of data compression
  with autoencoders.
- EMNIST: Cohen et al., 2017. DIV2K: Agustsson and Timofte, 2017.

## License

MIT
