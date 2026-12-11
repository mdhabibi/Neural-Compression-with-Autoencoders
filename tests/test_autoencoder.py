import json
import pytest
import torch

from neural_compression.codec import decode, encode
from neural_compression.metrics import psnr, ssim
from neural_compression.models import ConvAutoencoder, EMNISTAutoencoder


@pytest.mark.parametrize("variant", [1, 2, 3, 4])
def test_emnist_shapes_and_bottleneck(variant):
    m = EMNISTAutoencoder(variant)
    x = torch.rand(5, 1, 28, 28)
    assert m.encoder(x).shape == (5, 32)
    assert m(x).shape == x.shape


def test_emnist_parameter_count_matches_keras_design():
    # Keras summaries in legacy-keras-emnist/notebooks: encoder 494,112, decoder 543,489.
    m = EMNISTAutoencoder(1)
    n_enc = sum(p.numel() for p in m.encoder.parameters())
    n_dec = sum(p.numel() for p in m.decoder.parameters())
    assert (n_enc, n_dec) == (494_112, 543_489)


@pytest.mark.parametrize("size", [(64, 64), (100, 77)])
def test_conv_codec_roundtrip_any_size(size):
    m = ConvAutoencoder(latent_channels=4, stages=3, width=16).eval()
    img = torch.rand(3, *size)
    out = decode(m, encode(m, img))
    assert out.shape == img.shape and 0 <= out.min() and out.max() <= 1


def test_metrics_identity():
    x = torch.rand(2, 3, 32, 32)
    assert torch.allclose(ssim(x, x), torch.ones(2), atol=1e-5)
    assert (psnr(x, x) > 100).all()


def test_training_logs_to_mlflow(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from torch.utils.data import TensorDataset

    from neural_compression.tracking import Tracker
    from neural_compression.train import fit

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    tracker = Tracker(True, "test", uri)
    data = TensorDataset(torch.rand(16, 1, 28, 28))
    with tracker.run("smoke", {"lr": 1e-3}):
        fit(EMNISTAutoencoder(1), data, data, 2, 8, 1e-3, tmp_path / "m.pt", tracker=tracker)
    runs = mlflow.search_runs(experiment_names=["test"])
    assert len(runs) == 1 and "metrics.val_psnr" in runs.columns
    assert runs["params.lr"].iloc[0] == "0.001"


def test_tracker_disabled_is_noop(tmp_path):
    from neural_compression.tracking import Tracker

    t = Tracker(False, "x")
    with t.run("r", {"a": 1}):
        t.metrics({"m": 1.0}, step=1)
        t.artifact(tmp_path / "missing")


def test_compare_against_jpeg(tmp_path):
    from PIL import Image

    from neural_compression.compare import compare
    m = ConvAutoencoder(latent_channels=4, stages=3, width=16).eval()
    arr = (torch.rand(96, 80, 3) * 255).byte().numpy()
    Image.fromarray(arr).save(tmp_path / "x.png")
    r = compare(m, tmp_path / "x.png", crop=32, save_dir=tmp_path / "out", codecs=["jpeg", "webp"])
    assert r["jpeg"]["bytes"] > 0 and r["webp"]["bytes"] > 0 and r["autoencoder"]["bytes"] > 0
    assert (tmp_path / "out" / "x_orig_ae_jpeg_webp.png").exists()


def test_fixed_validation_patches_are_stable(tmp_path):
    from PIL import Image

    from neural_compression.data import ImagePatches
    Image.fromarray((torch.rand(200, 200, 3) * 255).byte().numpy()).save(tmp_path / "a.png")
    ds = ImagePatches(tmp_path, patch=64, n_samples=5, fixed=True)
    assert torch.equal(ds[2][0], ds[2][0])


@pytest.mark.parametrize("arch", ["bmshj2018-hyperprior", "mbt2018-mean"])
def test_learned_codec_roundtrip_and_rate(arch, tmp_path):
    pytest.importorskip("compressai")
    from neural_compression.codec import decode as dec, encode as enc, load_model
    from neural_compression.learned import build_model, rd_loss
    from neural_compression.train_learned import _save

    m = build_model(arch, N=16, M=24)
    x = torch.rand(2, 3, 64, 64)
    r = rd_loss(m(x), x, 0.0067)
    assert r["bpp"] > 0 and torch.isfinite(r["loss"])
    _save(m, tmp_path / "m.pt")
    m2 = load_model(tmp_path / "m.pt")
    img = torch.rand(3, 70, 90)
    blob = enc(m2, img)
    out = dec(m2, blob)
    assert out.shape == img.shape
    assert blob[:4] == b"NCL2" and len(blob) < img.numel()  # real compressed bitstream


def test_learned_training_lowers_loss(tmp_path):
    pytest.importorskip("compressai")
    from torch.utils.data import TensorDataset

    from neural_compression.learned import build_model
    from neural_compression.train_learned import fit_learned

    torch.manual_seed(0)
    x = torch.rand(1, 3, 64, 64).repeat(8, 1, 1, 1)
    m = build_model("mbt2018-mean", N=16, M=24)
    fit_learned(m, TensorDataset(x), TensorDataset(x), 0.0067, 6, 8, 1e-3, tmp_path / "m.pt")
    hist = json.loads((tmp_path / "m.history.json").read_text())
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]


def test_photon_coder_is_lossless_and_beats_flat_model():
    pytest.importorskip("constriction")
    import numpy as np

    from neural_compression.photon import decode, encode, fit_model, pack_model, unpack_model

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:64, :64]
    r = np.hypot(yy - 32, xx - 32)
    rate = 0.02 * (1 + np.cos(r / 2) ** 2) / (1 + r / 8)          # ring-like photon pattern
    frames = rng.poisson(rate * 40, size=(60, 64, 64)).astype(np.uint16)
    frames[0, 5, 5] = 900                                          # escape path
    p = unpack_model(pack_model(fit_model(frames[10:])))
    flat = np.full_like(p, 1 / p.size)
    for x in frames[:10]:
        assert np.array_equal(decode(encode(x, p), p), x)
    assert sum(len(encode(x, p)) for x in frames[:10]) < sum(len(encode(x, flat)) for x in frames[:10])
