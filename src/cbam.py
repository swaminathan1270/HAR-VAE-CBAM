"""
Convolutional Block Attention Module (CBAM).
Applies channel attention (what to focus on) followed by spatial
attention (where to focus) to refine convolutional feature maps.
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Learns which feature channels are most informative."""

    def __init__(self, in_ch, r=16):
        super().__init__()
        mid = max(1, in_ch // r)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch, mid), nn.ReLU(),
            nn.Linear(mid, in_ch),
        )
        self.sig = nn.Sigmoid()

    def forward(self, x):
        s = self.sig(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        return x * s.unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    """Learns where in the feature map to focus."""

    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        mx, _ = x.max(1, keepdim=True)
        return x * self.sig(self.conv(torch.cat([avg, mx], 1)))


class CBAM(nn.Module):
    """Sequential channel-then-spatial attention."""

    def __init__(self, in_ch, r=16, k=7):
        super().__init__()
        self.ca = ChannelAttention(in_ch, r)
        self.sa = SpatialAttention(k)

    def forward(self, x):
        return self.sa(self.ca(x))
