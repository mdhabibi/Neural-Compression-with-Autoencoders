"""Autoencoder architectures.

``EMNISTAutoencoder`` is a faithful port of the original Keras models
(model01-04). ``ConvAutoencoder`` keeps the same design principles (strided
convolutions for downsampling, transposed convolutions for upsampling, sigmoid
output) but uses a convolutional bottleneck, so it works on images of any size.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# Index of the decoder ConvTranspose layer that carries stride 2, per variant.
# model01 -> 3rd layer, model02 -> 4th, model03 -> 2nd, model04 -> 1st.
_UPSAMPLE_AT = {1: 2, 2: 3, 3: 1, 4: 0}


def keras_init_(module: nn.Module) -> None:
    """Match Keras defaults: Glorot-uniform weights, zero biases."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


def _deconv(cin: int, cout: int, stride: int) -> nn.ConvTranspose2d:
    # Equivalent to Keras Conv2DTranspose(kernel 3, padding='same').
    return nn.ConvTranspose2d(cin, cout, 3, stride=stride, padding=1,
                              output_padding=stride - 1)


class EMNISTAutoencoder(nn.Module):
    """Dense-bottleneck autoencoder for 28x28 grayscale images (original design)."""

    def __init__(self, variant: int = 1, latent_dim: int = 32, size: int = 28):
        super().__init__()
        if variant not in _UPSAMPLE_AT:
            raise ValueError("variant must be 1, 2, 3 or 4")
        h = size // 2
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * h * h, latent_dim), nn.ReLU(),
        )
        chans = [64, 64, 64, 64, 32]
        up = _UPSAMPLE_AT[variant]
        layers: list[nn.Module] = [
            nn.Linear(latent_dim, 64 * h * h), nn.ReLU(), nn.Unflatten(1, (64, h, h)),
        ]
        for i in range(4):
            layers += [_deconv(chans[i], chans[i + 1], 2 if i == up else 1), nn.ReLU()]
        layers += [_deconv(32, 1, 1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*layers)
        keras_init_(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ConvAutoencoder(nn.Module):
    """Fully convolutional autoencoder for high-resolution images.

    Each stage halves the resolution with a strided convolution. With
    ``stages`` downsampling steps and ``latent_channels`` bottleneck channels,
    an H x W x C image becomes an (H/2^s) x (W/2^s) x latent_channels code.
    """

    def __init__(self, in_channels: int = 3, latent_channels: int = 8, stages: int = 4,
                 width: int = 64):
        super().__init__()
        self.stages, self.latent_channels, self.in_channels = stages, latent_channels, in_channels
        enc: list[nn.Module] = [nn.Conv2d(in_channels, width, 3, padding=1), nn.ReLU()]
        for _ in range(stages):
            enc += [nn.Conv2d(width, width, 3, stride=2, padding=1), nn.ReLU(),
                    nn.Conv2d(width, width, 3, padding=1), nn.ReLU()]
        enc += [nn.Conv2d(width, latent_channels, 3, padding=1), nn.Sigmoid()]
        self.encoder = nn.Sequential(*enc)
        dec: list[nn.Module] = [_deconv(latent_channels, width, 1), nn.ReLU()]
        for _ in range(stages):
            dec += [_deconv(width, width, 2), nn.ReLU(), _deconv(width, width, 1), nn.ReLU()]
        dec += [_deconv(width, in_channels, 1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec)
        keras_init_(self)

    @property
    def factor(self) -> int:
        return 2 ** self.stages

    def compression_ratio(self, latent_bits: int = 8) -> float:
        """Raw 8-bit image size divided by quantised latent size."""
        return (self.factor ** 2 * self.in_channels * 8) / (self.latent_channels * latent_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))
