import numpy as np
import pytest

from sciencodec import Codec
from sciencodec.data import gaussian_random_field, lognormal_field
from sciencodec.guarantee import decode_residual, encode_residual
from sciencodec.model import FieldHyperprior


@pytest.fixture(scope="module")
def codec():
    # Untrained weights are enough to test the container and the error bound.
    return Codec(FieldHyperprior(N=16, M=24))


@pytest.mark.parametrize("eps", [1e-1, 1e-3, 1e-5])
def test_residual_layer_respects_bound(eps):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 70)).astype(np.float32)
    x_hat = x + rng.standard_normal(x.shape) * 0.3
    out = decode_residual(encode_residual(x, x_hat, eps), x_hat, eps)
    assert np.abs(out.astype(np.float64) - x).max() <= eps


@pytest.mark.parametrize("shape", [(64, 64), (100, 37), (3, 70, 90)])
@pytest.mark.parametrize("eps", [1e-2, 1e-4])
def test_codec_roundtrip_within_bound(codec, shape, eps):
    x = gaussian_random_field(shape, seed=1) if len(shape) == 2 else np.stack(
        [gaussian_random_field(shape[1:], seed=i) for i in range(shape[0])])
    out = codec.decompress(codec.compress(x, eps))
    assert out.shape == x.shape and out.dtype == np.float32
    assert np.abs(out.astype(np.float64) - x).max() <= eps


def test_heavy_tailed_field(codec):
    x = lognormal_field((80, 80), seed=3) * 1e5
    eps = 1e-3 * float(x.max() - x.min())
    out = codec.decompress(codec.compress(x, eps))
    assert np.abs(out.astype(np.float64) - x).max() <= eps


def test_without_bound_is_lossy_but_valid(codec):
    x = gaussian_random_field((64, 64), seed=2)
    out = codec.decompress(codec.compress(x))
    assert out.shape == x.shape and np.isfinite(out).all()


def test_rejects_bad_stream(codec):
    with pytest.raises(ValueError):
        codec.decompress(b"nope")
