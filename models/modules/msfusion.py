"""
Multi-Scale Feature Fusion (MSFF) module.
Aggregates features from multiple scales using attention-weighted fusion.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class ASPPModule(nn.Module):
    """Single ASPP branch: conv + bn + relu with dilation."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, dilation: int):
        super().__init__()
        padding = dilation if kernel_size > 1 else 0
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling."""

    def __init__(self, in_channels: int, out_channels: int = 256,
                 dilations: List[int] = (6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([
            ASPPModule(in_channels, out_channels, 1, 1),
            *[ASPPModule(in_channels, out_channels, 3, d) for d in dilations],
        ])
        # Global average pooling branch
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        n_branches = len(dilations) + 2  # conv1x1 + dilated branches + global
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * n_branches, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        outs = [branch(x) for branch in self.branches]
        gp   = self.global_pool(x)
        gp   = F.interpolate(gp, size=(h, w), mode="bilinear", align_corners=False)
        outs.append(gp)
        return self.project(torch.cat(outs, dim=1))


class FeaturePyramidFusion(nn.Module):
    """
    Lightweight FPN-style fusion: fuse features from
    multiple encoder stages at a target resolution.
    """

    def __init__(self, in_channels_list: List[int], out_channels: int = 256):
        super().__init__()
        self.laterals = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for c in in_channels_list
        ])
        self.merge = nn.Sequential(
            nn.Conv2d(out_channels * len(in_channels_list),
                      out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        target_size = features[0].shape[2:]
        outs = []
        for lateral, feat in zip(self.laterals, features):
            f = lateral(feat)
            if f.shape[2:] != target_size:
                f = F.interpolate(f, size=target_size,
                                  mode="bilinear", align_corners=False)
            outs.append(f)
        return self.merge(torch.cat(outs, dim=1))
