"""Stage 01: strong handcrafted features (the Gauss map) + a learnable network. Shows the dataset CAN be learned.

stage01_ver01 GaussMapCNN (feature set gauss_image): [4, n, n] pair image -> 2D ResNet with circular padding.
  - rotation: the channels are invariant
  - cyclic shift of the start point = diagonal shift of the image -> circular padding conv is equivariant, global
    pooling makes it invariant (strided convs break exactness, augmentation covers the rest)
  - direction reversal, mirror: augmentation (mirroring flips the sign of the Gauss channel; all 10 knots are
    amphichiral, so the label stays)
"""

import torch
import torch.nn as nn


def circular_conv3x3(c_in: int, c_out: int, stride: int = 1) -> nn.Conv2d:
    """3x3 convolution that wraps around the image borders: the pair image of a closed chain is periodic"""
    return nn.Conv2d(c_in, c_out, 3, stride, 1, padding_mode="circular", bias=False)


class Block(nn.Module):
    """ResNet basic block: two 3x3 convs + skip connection (1x1 conv when the shape changes)"""

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = circular_conv3x3(c_in, c_out, stride)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = circular_conv3x3(c_out, c_out)
        self.bn2 = nn.BatchNorm2d(c_out)
        same_shape = stride == 1 and c_in == c_out
        self.skip = (
            nn.Identity()
            if same_shape
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class GaussMapCNN(nn.Module):
    """stem -> 4 stages of 2 blocks (width w, 2w, 4w, 6w; stages 2-4 halve the resolution) -> mean pool -> classes"""

    channels_last = True  # train.py converts the network: faster convolutions

    def __init__(self, dims: dict, width: int = 48, n_classes: int = 10) -> None:
        super().__init__()
        c_in = dims["pair_image"][0]
        self.stem = nn.Sequential(circular_conv3x3(c_in, width), nn.BatchNorm2d(width), nn.GELU())
        stage_widths = [width, 2 * width, 4 * width, 6 * width]
        blocks, c_prev = [], width
        for stage, c in enumerate(stage_widths):
            blocks += [Block(c_prev, c, stride=1 if stage == 0 else 2), Block(c, c)]
            c_prev = c
        self.body = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.LayerNorm(c_prev), nn.Linear(c_prev, n_classes))

    def forward(self, inputs: dict) -> torch.Tensor:
        h = self.body(self.stem(inputs["pair_image"]))
        return self.head(h.mean((2, 3)))
