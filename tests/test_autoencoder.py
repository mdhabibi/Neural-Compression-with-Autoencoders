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
