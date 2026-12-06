"""YOLO26 feature extraction blocks built from PyTorch operators."""

import math

import torch
from torch import nn


class Conv(nn.Module):
    def __init__(self, c1, c2, kernel=1, stride=1, groups=1, activation=True):
        super().__init__()
        self.conv = nn.Conv2d(
            c1, c2, kernel, stride, kernel // 2, groups=groups, bias=False
        )
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if activation else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(Conv):
    def __init__(self, c1, c2, kernel=1):
        super().__init__(c1, c2, kernel, groups=math.gcd(c1, c2))


class Bottleneck(nn.Module):
    def __init__(self, channels, shortcut=True, kernels=(3, 3), expansion=0.5):
        super().__init__()
        hidden = int(channels * expansion)
        self.cv1 = Conv(channels, hidden, kernels[0])
        self.cv2 = Conv(hidden, channels, kernels[1])
        self.add = shortcut

    def forward(self, x):
        features = self.cv2(self.cv1(x))
        return x + features if self.add else features


class C3k(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.cv1 = Conv(channels, hidden)
        self.cv2 = Conv(channels, hidden)
        self.cv3 = Conv(2 * hidden, channels)
        # Preserve the initialization sequence of the reference C3 base block.
        self.m = nn.Sequential(
            *(Bottleneck(hidden, kernels=(1, 3), expansion=1.0) for _ in range(2))
        )
        self.m = nn.Sequential(*(Bottleneck(hidden, expansion=1.0) for _ in range(2)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class Attention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.num_heads = heads
        self.head_dim = channels // heads
        self.key_dim = self.head_dim // 2
        self.scale = self.key_dim**-0.5
        self.qkv = Conv(channels, channels + 2 * heads * self.key_dim, activation=False)
        self.proj = Conv(channels, channels, activation=False)
        self.pe = Conv(channels, channels, 3, groups=channels, activation=False)

    def forward(self, x):
        batch, channels, height, width = x.shape
        qkv = self.qkv(x).view(batch, self.num_heads, -1, height * width)
        query, key, value = qkv.split((self.key_dim, self.key_dim, self.head_dim), 2)
        weights = ((query.transpose(-2, -1) @ key) * self.scale).softmax(-1)
        attended = (value @ weights.transpose(-2, -1)).view(
            batch, channels, height, width
        )
        position = self.pe(value.reshape(batch, channels, height, width))
        return self.proj(attended + position)


class PSABlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = Attention(channels, max(channels // 64, 1))
        self.ffn = nn.Sequential(
            Conv(channels, channels * 2), Conv(channels * 2, channels, activation=False)
        )

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.ffn(x)


class C3k2(nn.Module):
    def __init__(self, c1, c2, repeats=1, nested=False, expansion=0.5, attention=False):
        super().__init__()
        self.c = int(c2 * expansion)
        self.cv1 = Conv(c1, 2 * self.c)
        self.cv2 = Conv((2 + repeats) * self.c, c2)
        # The upstream constructor initializes its parent blocks before replacing
        # them. Keep these RNG draws so a fixed seed initializes later layers equally.
        self.m = nn.ModuleList(
            Bottleneck(self.c, expansion=1.0) for _ in range(repeats)
        )
        self.m = nn.ModuleList(self._block(nested, attention) for _ in range(repeats))

    def _block(self, nested, attention):
        if attention:
            return nn.Sequential(Bottleneck(self.c), PSABlock(self.c))
        return C3k(self.c) if nested else Bottleneck(self.c)

    def forward(self, x):
        parts = list(self.cv1(x).chunk(2, dim=1))
        for block in self.m:
            parts.append(block(parts[-1]))
        return self.cv2(torch.cat(parts, dim=1))


class C2PSA(nn.Module):
    def __init__(self, channels, repeats=1):
        super().__init__()
        self.c = channels // 2
        self.cv1 = Conv(channels, channels)
        self.cv2 = Conv(channels, channels)
        self.m = nn.Sequential(*(PSABlock(self.c) for _ in range(repeats)))

    def forward(self, x):
        bypass, features = self.cv1(x).split((self.c, self.c), dim=1)
        return self.cv2(torch.cat((bypass, self.m(features)), dim=1))


class SPPF(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cv1 = Conv(channels, channels // 2, activation=False)
        self.cv2 = Conv(channels * 2, channels)
        self.m = nn.MaxPool2d(5, stride=1, padding=2)

    def forward(self, x):
        levels = [self.cv1(x)]
        for _ in range(3):
            levels.append(self.m(levels[-1]))
        return x + self.cv2(torch.cat(levels, dim=1))


class Concat(nn.Module):
    def forward(self, tensors):
        return torch.cat(tensors, dim=1)
