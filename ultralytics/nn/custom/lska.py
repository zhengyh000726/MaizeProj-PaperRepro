# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""PGSA (Pyramid-Gated Strip Attention) and its SPPF-style wrapper PGSA_SPPF.

The strip-attention core follows the separable large-kernel idea of LSKA
(Lau & Li, "Large Separable Kernel Attention"), adopted here in its dilation-free
two-strip form: a large k×k depthwise kernel is decomposed into two chained 1-D
depthwise kernels (1×k followed by k×1), giving a large effective receptive field at
O(k) instead of O(k²) parameters. The result is used as an unnormalised multiplicative
attention map (Hadamard gating, same as the original VAN/LSKA design — no sigmoid).

PGSA_SPPF is a drop-in replacement for YOLO26's `SPPF`: identical channel layout and
shortcut behaviour, with the gated strip attention inserted between the multi-scale
pooling concatenation and the output 1×1 conv — pyramid context first, strip-attention
recalibration second.

Compatibility: the module file keeps its historical name `lska.py` and the wrapper keeps
the submodule attribute `self.lska`, and the legacy class aliases `LSKA` / `SPPF_LSKA`
are preserved below — together these keep state dicts and pickled checkpoints from
earlier runs (saved as `SPPF_LSKA`) loadable without key remapping.
"""

from __future__ import annotations

import torch
from torch import nn

from ultralytics.nn.modules.conv import Conv

__all__ = ("PGSA", "PGSA_SPPF", "LSKA", "SPPF_LSKA")  # 后两个为历史别名


class PGSA(nn.Module):
    """Gated strip attention: two chained 1-D depthwise convolutions + pointwise + Hadamard gate.

    Args:
        dim (int): Number of input (and output) channels.
        strip_k (int): Side length of the equivalent large kernel; internally split into 1×k and k×1.
    """

    def __init__(self, dim: int, strip_k: int = 7):
        super().__init__()
        self.dw_h = nn.Conv2d(
            dim, dim, kernel_size=(1, strip_k), stride=1, padding=(0, strip_k // 2), groups=dim, bias=False
        )
        self.dw_v = nn.Conv2d(
            dim, dim, kernel_size=(strip_k, 1), stride=1, padding=(strip_k // 2, 0), groups=dim, bias=False
        )
        self.pw = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        attn = self.pw(self.dw_v(self.dw_h(x)))
        return identity * attn


class PGSA_SPPF(nn.Module):
    """SPPF with pyramid-gated strip attention, drop-in replacement for YOLO26 `SPPF`.

    Keeps SPPF's exact interface (`c1, c2, k, n, shortcut`) and channel layout so YAML rows can
    be swapped in place: the concatenated multi-scale pooling features pass through a gated
    strip attention block before the output convolution.

    Args:
        c1 (int): Input channels.
        c2 (int): Output channels.
        k (int): MaxPool kernel size (same meaning as SPPF).
        n (int): Number of chained pooling operations.
        shortcut (bool): Whether to add the input as a residual (only when c1 == c2).
        strip_k (int): Side length of the strip attention kernel.

    Note:
        The submodule attribute is intentionally still named ``lska``: checkpoints from earlier
        runs store their state dict under ``...lska.*`` keys, and renaming it would orphan them.
    """

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False, strip_k: int = 7):
        """Initialize PGSA_SPPF with the same channel structure as SPPF plus the attention block."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.lska = PGSA(c_ * (n + 1), strip_k=strip_k)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool at n scales, recalibrate with gated strip attention, then project to c2 channels."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(self.n))
        y = self.lska(torch.cat(y, 1))
        y = self.cv2(y)
        return y + x if self.add else y

LSKA = PGSA
SPPF_LSKA = PGSA_SPPF
