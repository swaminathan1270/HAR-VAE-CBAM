"""
AM-DLFC: Attention-Mechanism-Based Deep Learning Feature Combination.
Dual modality-specific CNN pipelines (accelerometer + gyroscope), each
with CBAM attention, fused before a shared classifier head.
"""

import torch
import torch.nn as nn

from cbam import CBAM


class ConvBlock(nn.Module):
    """Conv2D -> BatchNorm -> ReLU -> CBAM -> optional MaxPool -> Dropout."""

    def __init__(self, in_ch, out_ch, pool=False, drop=0.25):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )
        self.cbam = CBAM(out_ch)
        self.pool = nn.MaxPool2d(2, stride=2, ceil_mode=True) if pool else None
        self.dropout = nn.Dropout2d(drop)

    def forward(self, x):
        x = self.cbam(self.conv(x))
        if self.pool:
            x = self.pool(x)
        return self.dropout(x)


class AMDLFC(nn.Module):
    """
    Dual independent pipelines fused before shared classification blocks.

        Acc branch:  B1(pool) -> B2 -> B3 -> pool(B2+B3) --+
                                                              +--> Fusion -> B4 -> B5 -> pool(B4+B5) -> B6 -> Head
        Gyro branch: B1(pool) -> B2 -> B3 -> pool(B2+B3) --+

    Feature combination follows the AM-DLFC paper: outputs of B2+B3 are
    added, and likewise B4+B5, before pooling.
    """

    def __init__(self, in_ch=3, num_classes=18):
        super().__init__()

        # Accelerometer branch
        self.acc_b1 = ConvBlock(in_ch, 32, pool=True)
        self.acc_b2 = ConvBlock(32, 64)
        self.acc_b3 = ConvBlock(64, 64)
        self.acc_pool = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        # Gyroscope branch
        self.gyro_b1 = ConvBlock(in_ch, 32, pool=True)
        self.gyro_b2 = ConvBlock(32, 64)
        self.gyro_b3 = ConvBlock(64, 64)
        self.gyro_pool = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        # Multimodal fusion (64 + 64 = 128 channels)
        self.fusion = nn.Sequential(
            nn.Conv2d(128, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.fusion_cbam = CBAM(128)

        # Shared blocks
        self.b4 = ConvBlock(128, 128)
        self.b5 = ConvBlock(128, 128)
        self.shared_pool = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.b6 = ConvBlock(128, 256)

        # Classifier head
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, 48), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(48, 32), nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def _branch(self, x, b1, b2, b3, pool):
        """Single modality branch with feature combination (B2 + B3)."""
        x = b1(x)
        x2 = b2(x)
        x3 = b3(x2)
        return pool(x2 + x3)

    def forward(self, acc, gyro):
        a = self._branch(acc, self.acc_b1, self.acc_b2, self.acc_b3, self.acc_pool)
        g = self._branch(gyro, self.gyro_b1, self.gyro_b2, self.gyro_b3, self.gyro_pool)

        fused = self.fusion_cbam(self.fusion(torch.cat([a, g], 1)))

        b4 = self.b4(fused)
        b5 = self.b5(b4)
        x = self.b6(self.shared_pool(b4 + b5))

        return self.head(self.gap(x))
