from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, roi_align


class CenterNetP2Head(nn.Module):
    """Anchor-free CenterNet head on stride-4 P2 feature map (1 class: character)."""

    def __init__(self, in_dim: int = 256, hidden_dim: int = 128) -> None:
        super().__init__()
        self.hm_head = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )
        self.wh_head = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, 2, kernel_size=1),
        )
        self.off_head = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, 2, kernel_size=1),
        )
        # Initialize heatmap bias to -log((1 - 0.1) / 0.1) for Focal Loss stability
        nn.init.constant_(self.hm_head[-1].bias, -math.log((1.0 - 0.1) / 0.1))

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        hm_logits = self.hm_head(feat)  # (B, 1, H/4, W/4)
        wh = F.softplus(self.wh_head(feat))  # (B, 2, H/4, W/4) positive size in stride units
        off = torch.sigmoid(self.off_head(feat))  # (B, 2, H/4, W/4) in (0, 1)
        return {"hm_logits": hm_logits, "wh": wh, "off": off}


@torch.no_grad()
def decode_centernet_peaks(
    hm_logits: torch.Tensor,
    wh: torch.Tensor,
    off: torch.Tensor,
    img_sizes: torch.Tensor,
    stride: int = 4,
    score_thresh: float = 0.30,
    max_objs: int = 700,
    nms_iou: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast GPU CenterNet peak decoding + optional NMS.

    Returns:
        bboxes: (B, N_out, 4) [x_min, y_min, w, h] in resized image pixels
        scores: (B, N_out) float32
        mask: (B, N_out) bool
    """
    bsz, _, fh, fw = hm_logits.shape
    device = hm_logits.device
    hm = torch.sigmoid(hm_logits.float())

    # 3x3 local maximum suppression (native GPU MaxPool)
    hmax = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
    keep = (hmax == hm).float()
    hm_peaks = (hm * keep).view(bsz, -1)

    k = min(max_objs, fh * fw)
    topk_scores, topk_inds = torch.topk(hm_peaks, k=k, dim=1)

    ys = (topk_inds // fw).float()
    xs = (topk_inds % fw).float()

    wh_flat = wh.float().view(bsz, 2, -1).permute(0, 2, 1)  # (B, H*W, 2)
    off_flat = off.float().view(bsz, 2, -1).permute(0, 2, 1)

    idx_exp = topk_inds.unsqueeze(-1).expand(-1, -1, 2)
    pred_wh = torch.gather(wh_flat, 1, idx_exp) * float(stride)
    pred_off = torch.gather(off_flat, 1, idx_exp)

    cx = (xs + pred_off[..., 0]) * float(stride)
    cy = (ys + pred_off[..., 1]) * float(stride)
    bw = pred_wh[..., 0].clamp(min=2.0)
    bh = pred_wh[..., 1].clamp(min=2.0)

    x1 = cx - bw * 0.5
    y1 = cy - bh * 0.5
    x2 = cx + bw * 0.5
    y2 = cy + bh * 0.5

    max_kept = 1
    per_batch_boxes: list[torch.Tensor] = []
    per_batch_scores: list[torch.Tensor] = []

    for b in range(bsz):
        img_w = float(img_sizes[b, 0].item())
        img_h = float(img_sizes[b, 1].item())
        valid = topk_scores[b] >= score_thresh
        if not valid.any():
            per_batch_boxes.append(torch.zeros((0, 4), device=device, dtype=torch.float32))
            per_batch_scores.append(torch.zeros((0,), device=device, dtype=torch.float32))
            continue

        bx1 = x1[b, valid].clamp(0.0, img_w - 1.0)
        by1 = y1[b, valid].clamp(0.0, img_h - 1.0)
        bx2 = x2[b, valid].clamp(0.0, img_w)
        by2 = y2[b, valid].clamp(0.0, img_h)
        sc = topk_scores[b, valid]

        xyxy = torch.stack([bx1, by1, bx2, by2], dim=-1)
        if nms_iou < 1.0 and len(xyxy) > 1:
            keep_idx = nms(xyxy, sc, nms_iou)
            xyxy = xyxy[keep_idx]
            sc = sc[keep_idx]

        xywh = torch.stack(
            [
                xyxy[:, 0],
                xyxy[:, 1],
                (xyxy[:, 2] - xyxy[:, 0]).clamp(min=1.0),
                (xyxy[:, 3] - xyxy[:, 1]).clamp(min=1.0),
            ],
            dim=-1,
        )
        per_batch_boxes.append(xywh)
        per_batch_scores.append(sc)
        max_kept = max(max_kept, len(xywh))

    out_boxes = torch.zeros((bsz, max_kept, 4), device=device, dtype=torch.float32)
    out_scores = torch.zeros((bsz, max_kept), device=device, dtype=torch.float32)
    out_mask = torch.zeros((bsz, max_kept), device=device, dtype=torch.bool)

    for b in range(bsz):
        n = len(per_batch_boxes[b])
        if n > 0:
            out_boxes[b, :n] = per_batch_boxes[b]
            out_scores[b, :n] = per_batch_scores[b]
            out_mask[b, :n] = True

    return out_boxes, out_scores, out_mask


class RoIFeatureExtractor(nn.Module):
    """Extract per-character visual embeddings from P2 feature map via RoIAlign."""

    def __init__(self, in_dim: int = 256, out_dim: int = 256, output_size: int = 3, stride: int = 4) -> None:
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = 1.0 / float(stride)
        self.proj = nn.Sequential(
            nn.Linear(in_dim * output_size * output_size, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(
        self,
        feat: torch.Tensor,
        bboxes: torch.Tensor,
        char_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Args:
            feat: (B, C, H/4, W/4)
            bboxes: (B, N, 4) [x_min, y_min, w, h]
            char_mask: (B, N) bool
        Returns:
            vis_feat: (B, N, out_dim)
        """
        bsz, n_max, _ = bboxes.shape
        device = feat.device

        # Build batched RoI list [batch_idx, x1, y1, x2, y2] for valid chars only
        valid_b, valid_n = torch.where(char_mask)
        out = torch.zeros((bsz, n_max, self.proj[0].out_features), device=device, dtype=feat.dtype)
        if valid_b.numel() == 0:
            return out

        vb = bboxes[valid_b, valid_n].float()
        x1 = vb[:, 0]
        y1 = vb[:, 1]
        x2 = vb[:, 0] + vb[:, 2].clamp(min=1.0)
        y2 = vb[:, 1] + vb[:, 3].clamp(min=1.0)
        rois = torch.stack([valid_b.float(), x1, y1, x2, y2], dim=-1)

        pooled = roi_align(
            feat.float(),
            rois,
            output_size=(self.output_size, self.output_size),
            spatial_scale=self.spatial_scale,
            aligned=True,
        )
        flat = pooled.flatten(1).to(self.proj[0].weight.dtype)
        emb = self.proj(flat).to(out.dtype)
        out[valid_b, valid_n] = emb
        return out
