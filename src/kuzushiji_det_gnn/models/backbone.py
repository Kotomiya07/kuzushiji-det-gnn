from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.gn = nn.GroupNorm(num_groups=32 if out_ch % 32 == 0 else 8, num_channels=out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.conv(x)))


class FPNBackbone(nn.Module):
    """timm multi-scale backbone + top-down FPN returning stride-4 P2 feature map."""

    def __init__(
        self,
        backbone_name: str = "convnext_small.fb_in22k_ft_in1k_384",
        pretrained: bool = True,
        fpn_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        in_channels = self.encoder.feature_info.channels()
        self.fpn_dim = fpn_dim

        # Lateral 1x1 projections for strides (4, 8, 16, 32)
        self.laterals = nn.ModuleList(
            [nn.Conv2d(c, fpn_dim, kernel_size=1, bias=False) for c in in_channels]
        )
        self.smooths = nn.ModuleList(
            [_ConvGNAct(fpn_dim, fpn_dim, kernel_size=3) for _ in range(len(in_channels) - 1)]
        )
        self.out_conv = _ConvGNAct(fpn_dim, fpn_dim, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)  # [P2 (s4), P3 (s8), P4 (s16), P5 (s32)]
        lat = [l(f) for l, f in zip(self.laterals, feats)]

        # Top-down fusion down to P2 (stride 4)
        cur = lat[-1]
        for i in range(len(lat) - 2, -1, -1):
            up = F.interpolate(cur, size=lat[i].shape[-2:], mode="bilinear", align_corners=False)
            cur = self.smooths[i](lat[i] + up)

        return self.out_conv(cur)  # (B, fpn_dim, H/4, W/4)
