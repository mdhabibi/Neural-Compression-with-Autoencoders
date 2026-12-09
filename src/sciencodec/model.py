"""Single-channel scale-hyperprior codec built on CompressAI."""
from __future__ import annotations

import torch.nn as nn
from compressai.layers import GDN
from compressai.models import ScaleHyperprior
from compressai.models.utils import conv, deconv


class FieldHyperprior(ScaleHyperprior):
    """Scale hyperprior (Balle et al., 2018) adapted to one-channel float fields.

    Downsamples by 16 in the main path and 64 overall, so inputs are padded to
    multiples of 64 by the codec.
    """

    def __init__(self, N: int = 64, M: int = 96, in_ch: int = 1, **kwargs):
        super().__init__(N, M, **kwargs)
        self.g_a = nn.Sequential(
            conv(in_ch, N), GDN(N), conv(N, N), GDN(N), conv(N, N), GDN(N), conv(N, M),
        )
        self.g_s = nn.Sequential(
            deconv(M, N), GDN(N, inverse=True), deconv(N, N), GDN(N, inverse=True),
            deconv(N, N), GDN(N, inverse=True), deconv(N, in_ch),
        )
        self.hparams = {"N": N, "M": M, "in_ch": in_ch}
