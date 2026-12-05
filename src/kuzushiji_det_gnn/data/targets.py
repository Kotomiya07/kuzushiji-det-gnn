from __future__ import annotations

import torch


@torch.no_grad()
def build_centernet_targets_gpu(
    bboxes: torch.Tensor,
    char_mask: torch.Tensor,
    feat_h: int,
    feat_w: int,
    stride: int = 4,
    min_sigma: float = 0.8,
    max_radius: int = 12,
) -> dict[str, torch.Tensor]:
    """Fully vectorized GPU CenterNet target generator (zero Python per-char loops).

    Args:
        bboxes: (B, N, 4) [x_min, y_min, w, h] in resized image pixels.
        char_mask: (B, N) bool mask of valid characters.
        feat_h, feat_w: Feature map spatial size (H // stride, W // stride).
        stride: Feature map stride (4 for P2).

    Returns:
        heatmap: (B, 1, feat_h, feat_w) float32 in [0, 1]
        wh_target: (B, N, 2) float32 target (w/stride, h/stride) at center pixels
        off_target: (B, N, 2) float32 sub-pixel center offset
        center_ind: (B, N) long flattened spatial index (cy * feat_w + cx)
    """
    device = bboxes.device
    bsz, n_max, _ = bboxes.shape

    cx = (bboxes[..., 0] + bboxes[..., 2] * 0.5) / float(stride)
    cy = (bboxes[..., 1] + bboxes[..., 3] * 0.5) / float(stride)
    bw = (bboxes[..., 2] / float(stride)).clamp(min=1e-2)
    bh = (bboxes[..., 3] / float(stride)).clamp(min=1e-2)

    cx_int = cx.floor().long().clamp(0, feat_w - 1)
    cy_int = cy.floor().long().clamp(0, feat_h - 1)
    off_x = (cx - cx_int.float()).clamp(0.0, 1.0)
    off_y = (cy - cy_int.float()).clamp(0.0, 1.0)

    wh_target = torch.stack([bw, bh], dim=-1)
    off_target = torch.stack([off_x, off_y], dim=-1)
    center_ind = cy_int * feat_w + cx_int

    # Anisotropic Gaussian sigma proportional to char bbox size (handles tall kana h/w up to 6.4)
    sigma_x = (bw / 6.0).clamp(min=min_sigma, max=max_radius / 2.0)
    sigma_y = (bh / 6.0).clamp(min=min_sigma, max=max_radius / 2.0)

    # Local patch offsets [-R, R] around each center -> fully vectorized scatter_reduce(amax)
    grid = torch.arange(-max_radius, max_radius + 1, device=device, dtype=torch.long)
    gy, gx = torch.meshgrid(grid, grid, indexing="ij")  # (K, K)
    gx_flat = gx.reshape(1, 1, -1)  # (1, 1, P)
    gy_flat = gy.reshape(1, 1, -1)  # (1, 1, P)

    px = cx_int.unsqueeze(-1) + gx_flat  # (B, N, P)
    py = cy_int.unsqueeze(-1) + gy_flat  # (B, N, P)
    in_bounds = (px >= 0) & (px < feat_w) & (py >= 0) & (py < feat_h) & char_mask.unsqueeze(-1)

    px_safe = px.clamp(0, feat_w - 1)
    py_safe = py.clamp(0, feat_h - 1)
    flat_idx = (py_safe * feat_w + px_safe).reshape(bsz, -1)  # (B, N*P)

    dx2 = (gx_flat.float() ** 2) / (2.0 * sigma_x.unsqueeze(-1) ** 2)
    dy2 = (gy_flat.float() ** 2) / (2.0 * sigma_y.unsqueeze(-1) ** 2)
    vals = torch.exp(-(dx2 + dy2))
    vals = torch.where(in_bounds, vals, torch.zeros_like(vals)).reshape(bsz, -1)

    heatmap_flat = torch.zeros((bsz, feat_h * feat_w), device=device, dtype=torch.float32)
    heatmap_flat.scatter_reduce_(1, flat_idx, vals, reduce="amax", include_self=True)
    heatmap = heatmap_flat.view(bsz, 1, feat_h, feat_w)

    return {
        "heatmap": heatmap,
        "wh_target": wh_target,
        "off_target": off_target,
        "center_ind": center_ind,
    }
