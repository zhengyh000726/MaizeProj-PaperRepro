"""C2PSCA：把 C2PSA 中的多头自注意力（Attention）替换为坐标注意力（CoAtt）的变体。

来源：Desktop/maize_seg/ultralytics/nn/modules/block.py（PSCABlock / C2PSCA），
忠实移植，仅把文件内依赖收敛到本项目的 ``ultralytics.nn.modules.Conv``。

结构对照：
    - C2PSA: cv1 -> split -> [直通 a | Attention(b) + FFN(b)] -> concat -> cv2
    - C2PSCA: cv1 -> split -> [直通 a | CoAtt(b)  + FFN(b)] -> concat -> cv2
差异仅在注意力子层：把 O(S²) 的自注意力换成 O(H+W) 的坐标注意力，
在 P5 大感受野特征图上更轻量，同时保留位置编码能力。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv

__all__ = ("CoAtt", "PSCABlock", "C2PSCA")


class CoAtt(nn.Module):
    """坐标注意力（Coordinate Attention）。

    沿 H、W 两个方向分别做全局平均池化得到方向感知特征，拼接后经 1×1 卷积 +
    BN + Hardswish 编码，再拆开还原并各自生成 H/W 方向的 sigmoid 注意力权重，
    与输入逐元素相乘。相比通道注意力保留了位置信息。

    Args:
        channels (int): 输入/输出通道数。
        reduction (int): 中间瓶颈层的通道压缩比（下限 8 通道）。
    """

    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        assert channels > 0
        mip = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish(inplace=True)

        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)  # (b, c, h, 1) H 方向池化
        x_w = x.mean(dim=2, keepdim=True)  # (b, c, 1, w) W 方向池化

        x_w_t = x_w.permute(0, 1, 3, 2)  # (b, c, w, 1)
        y = torch.cat([x_h, x_w_t], dim=2)  # (b, c, h + w, 1)
        y = self.act(self.bn1(self.conv1(y)))

        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)  # 还原 (b, c, 1, w)

        a_h = self.sigmoid(self.conv_h(y_h))
        a_w = self.sigmoid(self.conv_w(y_w))

        return x * a_h * a_w


class PSCABlock(nn.Module):
    """PSA 风格的双子层块：坐标注意力子层 + FFN 子层，各带可选残差。"""

    def __init__(self, c: int, shortcut: bool = True):
        super().__init__()
        # 坐标注意力替代原 PSA 的多头自注意力
        self.attn = CoAtt(c)
        # FFN：1×1 卷积升维到 2c 再降回 c，末层无激活
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSCA(nn.Module):
    """C2PSA 的坐标注意力变体，签名与 C2PSA 完全一致（c1, c2, n, e）。"""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSCABlock(self.c) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))
