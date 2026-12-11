"""Build the README figures from docs/results.json (measured results only).

    python scripts/make_figures.py [--crops results/compare]

Architecture diagrams and charts need only matplotlib. The visual comparison
needs the side-by-side crops written by ``ncae-compare`` (default folder
results/compare); it is skipped if they are missing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"

INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"
OURS, OURS_V1, REF = "#c2410c", "#f2a679", "#7c3aed"
CODEC = {"AVIF": "#2563eb", "WebP": "#0d9488", "JPEG": "#9ca3af"}
FILL = {"conv": "#dbeafe", "deconv": "#dcfce7", "dense": "#fde68a", "code": "#fed7aa",
        "entropy": "#ede9fe", "io": "#f3f4f6", "nonlin": "#fce7f3"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# --------------------------------------------------------------- diagrams
def _box(ax, x, y, w, h, text, kind, sub=None, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=FILL[kind], ec=MUTED, lw=0.8))
    ax.text(x + w / 2, y + h / 2 + (0.11 if sub else 0), text, ha="center", va="center",
            fontsize=fs, color=INK, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.16, sub, ha="center", va="center", fontsize=7, color=MUTED)


def _arrow(ax, x0, y0, x1, y1, color=MUTED, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9,
                                 color=color, lw=1.0, linestyle=ls, shrinkA=1, shrinkB=1))


def _chain(ax, y, items, x0=0.2, w=1.05, gap=0.28, h=0.62, rtl=False):
    """Boxes joined by arrows; rtl=True lays them out right to left from x0."""
    xs = []
    step = -(w + gap) if rtl else (w + gap)
    x = x0
    for i, (text, kind, sub) in enumerate(items):
        _box(ax, x, y, w, h, text, kind, sub)
        if i:
            if rtl:
                _arrow(ax, x + w + gap, y + h / 2, x + w, y + h / 2)
            else:
                _arrow(ax, x - gap, y + h / 2, x, y + h / 2)
        xs.append(x)
        x += step
    return xs


def _legend(ax, x, y, kinds):
    names = {"conv": "Conv (/2 = stride-2 downsampling)", "deconv": "ConvTranspose (×2 = upsampling)",
             "dense": "Dense", "code": "Latent / compressed code", "entropy": "Entropy model / coder",
             "nonlin": "Quantisation", "io": "Image"}
    for k in kinds:
        ax.add_patch(FancyBboxPatch((x, y), 0.22, 0.16, boxstyle="round,pad=0.01",
                                    fc=FILL[k], ec=MUTED, lw=0.6))
        ax.text(x + 0.3, y + 0.08, names[k], va="center", fontsize=7.5, color=MUTED)
        x += 0.5 + 0.072 * len(names[k])


def fig_architecture_v1():
    fig, ax = plt.subplots(figsize=(11, 4.7))
    ax.set_xlim(0, 11.2), ax.set_ylim(-0.3, 4.65), ax.axis("off")
    w, gap = 1.42, 0.32
    ax.text(0.2, 4.4, "a  EMNIST autoencoder (port of the 2023 Keras models)", fontsize=11, weight="bold", color=INK)
    ax.text(0.2, 4.1, "encoder →", fontsize=8, color=MUTED)
    enc = [("Input", "io", "28×28×1"), ("Conv 32", "conv", "28×28"), ("Conv 64 /2", "conv", "14×14"),
           ("Conv 64", "conv", "14×14"), ("Conv 64", "conv", "14×14"), ("Dense 32", "code", "784 → 32 values")]
    xs = _chain(ax, 3.35, enc, w=w, gap=gap)
    last = xs[-1]
    ax.text(last + w, 1.95, "← decoder", fontsize=8, color=MUTED, ha="right")
    dec = [("Dense", "dense", "→ 14×14×64"), ("ConvT 64", "deconv", ""), ("ConvT 64", "deconv", ""),
           ("ConvT 64", "deconv", ""), ("ConvT 32", "deconv", ""), ("ConvT 1 + σ", "deconv", "28×28×1")]
    _chain(ax, 2.25, dec, x0=last, w=w, gap=gap, rtl=True)
    _arrow(ax, last + w / 2, 3.35, last + w / 2, 2.87)
    ax.text(5.6, 1.6, "The four variants differ only in which ConvT layer upsamples ×2:  "
            "model04 → 1st,  model03 → 2nd,  model01 → 3rd,  model02 → 4th",
            ha="center", fontsize=8, color=MUTED, style="italic")

    ax.text(0.2, 1.12, "b  High-resolution autoencoder (v1, any image size)", fontsize=11, weight="bold", color=INK)
    hr = [("Image", "io", "H×W×3"), ("Conv 64", "conv", ""), ("4× down-block", "conv", "Conv /2 → Conv"),
          ("Conv 8 + σ", "code", "H/16×W/16×8, zlib"), ("4× up-block", "deconv", "ConvT ×2 → ConvT"),
          ("ConvT 3 + σ", "deconv", "H×W×3")]
    _chain(ax, 0.2, hr, w=w, gap=gap)
    _legend(ax, 0.2, -0.28, ["io", "conv", "deconv", "dense", "code"])
    save(fig, "architecture_v1.png")


def fig_architecture_v2():
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.set_xlim(0, 11.2), ax.set_ylim(-0.35, 4.4), ax.axis("off")
    ax.text(0.2, 4.15, "v2  Rate-aware learned codec (mean-scale hyperprior, Minnen et al. 2018)",
            fontsize=11, weight="bold", color=INK)
    h, y = 0.62, 2.65
    boxes = [(0.2, 0.95, "x", "io", "image"), (1.45, 1.45, "Analysis gₐ", "conv", "4× Conv /2, GDN"),
             (3.2, 1.2, "y", "code", "H/16×W/16×192"), (4.7, 1.25, "Quantise ŷ", "nonlin", "train: + noise"),
             (6.25, 1.35, "Entropy\ncoder", "entropy", None), (7.9, 1.45, "Synthesis gₛ", "deconv", "4× ConvT ×2, IGDN"),
             (9.65, 0.95, "x̂", "io", "image")]
    for i, (x, w, txt, kind, sub) in enumerate(boxes):
        _box(ax, x, y, w, h, txt, kind, sub)
        if i:
            px, pw = boxes[i - 1][0], boxes[i - 1][1]
            _arrow(ax, px + pw, y + h / 2, x, y + h / 2)
    ax.text(6.925, 3.42, "bitstream  ŷ + ẑ  ≈ 0.2–0.3 bits/pixel", fontsize=7.5, color=OURS, ha="center",
            weight="bold")
    hy = 1.2
    hyper = [(3.2, 1.2, "Hyper hₐ", "conv", "Conv, 2× Conv /2"), (4.7, 1.25, "ẑ", "code", "side info, coded"),
             (6.25, 1.35, "Hyper hₛ", "deconv", "predicts μ, σ")]
    for i, (x, w, txt, kind, sub) in enumerate(hyper):
        _box(ax, x, hy, w, h, txt, kind, sub)
        if i:
            px, pw = hyper[i - 1][0], hyper[i - 1][1]
            _arrow(ax, px + pw, hy + h / 2, x, hy + h / 2)
    _arrow(ax, 3.8, y, 3.8, hy + h)
    _arrow(ax, 6.925, hy + h, 6.925, y, color=REF)
    ax.text(7.05, 2.25, "mean and scale of every latent\n→ probabilities for the coder", fontsize=7,
            color=REF, va="center")
    ax.text(0.2, 0.52, "Loss  =  λ · 255² · MSE(x, x̂)  +  bits per pixel(ŷ, ẑ)", fontsize=10, color=INK,
            family="DejaVu Sans Mono")
    ax.text(0.2, 0.18, "One model per quality level (CompressAI λ). No autoregressive context model, so "
            "decoding is parallel and suits streaming.", fontsize=8, color=MUTED)
    _legend(ax, 0.2, -0.3, ["conv", "deconv", "code", "nonlin", "entropy"])
    save(fig, "architecture_v2.png")


# ---------------------------------------------------------------- charts
def fig_rate_distortion(D):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    order = ["JPEG", "WebP", "AVIF", "CompressAI pretrained", "v1", "v2 (this repo)"]
    for ax, metric, label in ((axes[0], "psnr", "PSNR (dB) ↑"), (axes[1], "ssim", "SSIM ↑")):
        for name in order:
            p = D["rd"][name]
            pts = sorted(zip(p["bpp"], p[metric]))
            xs, ys = zip(*pts)
            if name in CODEC:
                # points come from different comparison runs, so they are not joined
                ax.plot(xs, ys, "o", color=CODEC[name], ms=6, label=name, alpha=0.95)
            elif name == "v1":
                ax.plot(xs, ys, "s", color=OURS_V1, ms=8, mec=OURS, mew=1, label="v1 autoencoder")
            elif name.startswith("CompressAI"):
                ax.plot(xs, ys, "D", color=REF, ms=7, label="Same architecture,\npretrained on Vimeo-90K")
            else:
                ax.plot(xs, ys, "-o", color=OURS, ms=8, lw=2.4, label="v2 (this repo)", zorder=5)
        ax.set_xlabel("bits per pixel (lower = smaller file)")
        ax.set_ylabel(label)
        ax.set_xlim(0.15, 0.32)
    axes[0].annotate("", xy=(0.196, 29.55), xytext=(0.187, 26.05),
                     arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.2))
    axes[0].text(0.194, 27.6, "v1 → v2\n+4.0 dB", fontsize=8.5, color=OURS)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Rate-distortion on 20 held-out DIV2K photos (2K resolution, equal file size per comparison)",
                 fontsize=11, x=0.02, ha="left", color=INK, weight="bold")
    fig.text(0.02, -0.03, "Each point is a mean over the 20 photos. Codec points come from separate comparison "
             "runs, each matched to one model's file sizes.", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "rate_distortion.png")


def fig_emnist(D):
    E = D["emnist"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    models = ["model01", "model02", "model03", "model04"]
    import numpy as np
    x = np.arange(4)
    k = [E["keras_best_val_mse"][m] for m in models]
    p = [E["pytorch_best_val_mse"][m] for m in models]
    ax.bar(x - 0.2, k, 0.38, color="#cbd5e1", label="Keras (2023)")
    ax.bar(x + 0.2, p, 0.38, color=OURS, label="PyTorch port")
    for i, (a, b) in enumerate(zip(k, p)):
        ax.text(i + 0.2, b + 0.0002, f"{b:.4f}", ha="center", fontsize=7.5, color=INK)
        ax.text(i - 0.2, a + 0.0002, f"{a:.4f}", ha="center", fontsize=7.5, color=MUTED)
    ax.set_xticks(x, ["model01\n(up @3)", "model02\n(up @4)", "model03\n(up @2)", "model04\n(up @1)"])
    ax.set_ylabel("best validation MSE ↓")
    ax.set_title("a  Port matches or beats the original", loc="left", fontsize=10.5, weight="bold", color=INK)
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    ep = lambda v: range(1, len(v) + 1)
    ax.plot(ep(E["model02_lr1e-3_warmup"]), E["model02_lr1e-3_warmup"], "-o", ms=3, color=OURS,
            label="model02, lr 1e-3 + 500-step warmup")
    ax.plot(ep(E["model02_lr1e-3_no_warmup"]), E["model02_lr1e-3_no_warmup"], "-o", ms=3, color=INK,
            label="model02, lr 1e-3, no warmup (collapsed)")
    ax.plot(ep(E["model01_lr1e-4"]), E["model01_lr1e-4"], "--", color=MUTED, lw=1.2,
            label="model01, lr 1e-4 (stable but slow)")
    ax.annotate("bottleneck dead:\nblank output", xy=(2.5, 8.7), xytext=(5.5, 12), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    ax.set_xlabel("epoch"), ax.set_ylabel("validation PSNR (dB) ↑")
    ax.set_ylim(6, 27)
    ax.set_title("b  Learning-rate warmup prevents bottleneck collapse", loc="left", fontsize=10.5,
                 weight="bold", color=INK)
    ax.legend(fontsize=7.5, loc="center right")
    fig.tight_layout()
    save(fig, "emnist_results.png")


def fig_training(D):
    v = D["v2_q2"]
    ep = range(1, len(v["val_psnr"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    ax = axes[0]
    ax.plot(ep, v["val_psnr"], color=OURS, lw=1.8)
    ax.set_xlabel("epoch"), ax.set_ylabel("validation PSNR (dB) ↑")
    ax.set_title("a  v2 quality rises ...", loc="left", fontsize=10.5, weight="bold", color=INK)
    ax = axes[1]
    ax.plot(ep, v["val_bpp"], color=OURS, lw=1.8)
    ax.set_xlabel("epoch"), ax.set_ylabel("estimated bits per pixel ↓")
    ax.set_title("b  ... while it learns to spend fewer bits", loc="left", fontsize=10.5, weight="bold", color=INK)
    fig.suptitle("v2 training, quality 2 (100 epochs on an Apple M-series GPU)", fontsize=11, x=0.02,
                 ha="left", weight="bold", color=INK)
    fig.text(0.02, -0.04, "Validation on fixed 256×256 crops of the 20 held-out photos; bits per pixel is the "
             "entropy model's estimate (actual files are within a few percent). Tracked in MLflow.",
             fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "training_curves.png")


# --------------------------------------------------------------- examples
def fig_examples(D, crops: Path):
    import numpy as np
    from PIL import Image

    rows = [("0809_orig_ae_jpeg_webp_avif.png", D["examples"]["0809_v2q3"], "v2 at ~0.3 bits/pixel"),
            ("0809_orig_ae_webp_avif.png", D["examples"]["0809_v1"], "v1 at ~0.2 bits/pixel")]
    if not all((crops / r[0]).exists() for r in rows):
        print("skip examples: crops not found in", crops)
        return
    tile, zoom = 512, (150, 150, 362, 362)  # 212 px detail from each 512 px crop
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.6), gridspec_kw={"hspace": 0.42})
    for r, (fname, labels, title) in enumerate(rows):
        img = np.asarray(Image.open(crops / fname).convert("RGB"))
        n = img.shape[1] // tile
        for c in range(5):
            ax = axes[r, c]
            ax.axis("off")
            if c >= n:
                continue
            t = img[:, c * tile:(c + 1) * tile][zoom[1]:zoom[3], zoom[0]:zoom[2]]
            ax.imshow(t, interpolation="nearest")
            name, info = list(labels.items())[c]
            col = OURS if "ours" in name else INK
            ax.set_title(name, fontsize=9.5, color=col, weight="bold", pad=14)
            ax.text(0.5, 1.02, info, transform=ax.transAxes, ha="center", fontsize=7.5, color=MUTED)
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, rotation=90, ha="right",
                        va="center", fontsize=9, color=INK)
    fig.suptitle("DIV2K 0809 (held out), 212×212 px detail enlarged; each row's codecs matched to the model's file size",
                 fontsize=10.5, x=0.02, ha="left", weight="bold", color=INK)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.02, wspace=0.06)
    save(fig, "visual_comparison.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--crops", type=Path, default=ROOT / "results" / "compare")
    a = p.parse_args()
    D = json.loads((ROOT / "docs" / "results.json").read_text())
    fig_architecture_v1()
    fig_architecture_v2()
    fig_rate_distortion(D)
    fig_emnist(D)
    fig_training(D)
    fig_examples(D, a.crops)


if __name__ == "__main__":
    main()
