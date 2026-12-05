from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sincos_box_encoding(norm_boxes: torch.Tensor, num_freqs: int = 8) -> torch.Tensor:
    """Sinusoidal encoding of normalized [cx, cy, w, h] -> (..., 4 * 2 * num_freqs)."""
    freqs = (2.0 ** torch.arange(num_freqs, device=norm_boxes.device, dtype=norm_boxes.dtype)) * math.pi
    angles = norm_boxes.unsqueeze(-1) * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(-2)


def _branchless_char_scale(
    bboxes: torch.Tensor,
    char_mask: torch.Tensor,
    char_med_size: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-page (scale_w, scale_h) of shape (B, 1) with ZERO GPU->CPU syncs."""
    if char_med_size is not None:
        return char_med_size[:, 0:1].clamp(min=1.0), char_med_size[:, 1:2].clamp(min=1.0)
    mask_f = char_mask.float()
    denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean_w = ((bboxes[..., 2].clamp(min=1.0) * mask_f).sum(dim=1, keepdim=True) / denom).clamp(min=1.0)
    mean_h = ((bboxes[..., 3].clamp(min=1.0) * mask_f).sum(dim=1, keepdim=True) / denom).clamp(min=1.0)
    return mean_w, mean_h


@torch.no_grad()
def build_knn_graph_gpu(
    bboxes: torch.Tensor,
    char_mask: torch.Tensor,
    img_sizes: torch.Tensor,
    k: int = 12,
    char_med_size: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% vectorized, zero-sync GPU k-NN graph builder for fixed-K dense GATv2."""
    bsz, n_max, _ = bboxes.shape
    device = bboxes.device

    cx = bboxes[..., 0] + bboxes[..., 2] * 0.5
    cy = bboxes[..., 1] + bboxes[..., 3] * 0.5
    bw = bboxes[..., 2].clamp(min=1.0)
    bh = bboxes[..., 3].clamp(min=1.0)

    med_w, med_h = _branchless_char_scale(bboxes, char_mask, char_med_size)

    w_img = img_sizes[:, 0:1].clamp(min=1.0)
    h_img = img_sizes[:, 1:2].clamp(min=1.0)
    pts = torch.stack([cx / w_img, cy / h_img], dim=-1)

    dist = torch.cdist(pts, pts, p=2)
    eye = torch.eye(n_max, device=device, dtype=torch.bool).unsqueeze(0)
    invalid_tgt = (~char_mask).unsqueeze(1) | eye
    dist_masked = dist.masked_fill(invalid_tgt, 1e6)

    k_eff = min(k, max(1, n_max - 1))
    top_d, top_idx = torch.topk(dist_masked, k=k_eff, dim=-1, largest=False)

    if k_eff < k:
        pad_k = k - k_eff
        top_idx = F.pad(top_idx, (0, pad_k), value=0)
        top_d = F.pad(top_d, (0, pad_k), value=1e6)

    knn_valid = (top_d < 1e5) & char_mask.unsqueeze(-1)
    knn_idx = torch.where(knn_valid, top_idx, torch.zeros_like(top_idx))

    idx_flat = knn_idx.reshape(bsz, -1)
    nb_x1 = torch.gather(bboxes[..., 0], 1, idx_flat).view(bsz, n_max, k)
    nb_y1 = torch.gather(bboxes[..., 1], 1, idx_flat).view(bsz, n_max, k)
    nb_w = torch.gather(bw, 1, idx_flat).view(bsz, n_max, k)
    nb_h = torch.gather(bh, 1, idx_flat).view(bsz, n_max, k)
    nb_cx = torch.gather(cx, 1, idx_flat).view(bsz, n_max, k)
    nb_cy = torch.gather(cy, 1, idx_flat).view(bsz, n_max, k)

    src_x1 = bboxes[..., 0].unsqueeze(-1)
    src_y1 = bboxes[..., 1].unsqueeze(-1)
    src_w = bw.unsqueeze(-1)
    src_h = bh.unsqueeze(-1)
    src_cx = cx.unsqueeze(-1)
    src_cy = cy.unsqueeze(-1)

    dx = (nb_cx - src_cx) / med_w.unsqueeze(-1)
    dy = (nb_cy - src_cy) / med_h.unsqueeze(-1)
    euclid = torch.sqrt(dx * dx + dy * dy + 1e-6)
    sin_t = dy / euclid
    cos_t = dx / euclid
    log_wr = torch.log(nb_w / src_w)
    log_hr = torch.log(nb_h / src_h)

    ix1 = torch.maximum(src_x1, nb_x1)
    ix2 = torch.minimum(src_x1 + src_w, nb_x1 + nb_w)
    iy1 = torch.maximum(src_y1, nb_y1)
    iy2 = torch.minimum(src_y1 + src_h, nb_y1 + nb_h)

    iw = (ix2 - ix1).clamp(min=0.0)
    ih = (iy2 - iy1).clamp(min=0.0)
    ux = (torch.maximum(src_x1 + src_w, nb_x1 + nb_w) - torch.minimum(src_x1, nb_x1)).clamp(min=1e-4)
    uy = (torch.maximum(src_y1 + src_h, nb_y1 + nb_h) - torch.minimum(src_y1, nb_y1)).clamp(min=1e-4)
    x_iou = iw / ux
    y_iou = ih / uy
    inter = iw * ih
    union = (src_w * src_h + nb_w * nb_h - inter).clamp(min=1e-4)
    box_iou = inter / union

    edge_attr = torch.stack(
        [
            dx.clamp(-10.0, 10.0),
            dy.clamp(-10.0, 10.0),
            euclid.clamp(0.0, 15.0),
            sin_t,
            cos_t,
            log_wr.clamp(-3.0, 3.0),
            log_hr.clamp(-3.0, 3.0),
            x_iou,
            y_iou,
            box_iou,
        ],
        dim=-1,
    )
    edge_attr = edge_attr * knn_valid.unsqueeze(-1).float()
    return knn_idx, knn_valid, edge_attr


class DenseKNNGATv2Layer(nn.Module):
    """Fused tensorized GATv2 over fixed-K neighbors with native RMSNorm (zero scatter atomics)."""

    def __init__(self, dim: int = 256, heads: int = 4, edge_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        self.norm1 = nn.RMSNorm(dim)
        self.lin_l = nn.Linear(dim, dim, bias=False)
        self.lin_r = nn.Linear(dim, dim, bias=False)
        self.lin_e = nn.Linear(edge_dim, dim, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.RMSNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        knn_idx: torch.Tensor,
        knn_valid: torch.Tensor,
        edge_emb: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_max, k = knn_idx.shape
        x = self.norm1(h)

        hl = self.lin_l(x).view(bsz, n_max, 1, self.heads, self.head_dim)
        hr_all = self.lin_r(x)

        flat_idx = knn_idx.reshape(bsz, -1).unsqueeze(-1).expand(-1, -1, self.dim)
        hr_nb = torch.gather(hr_all, 1, flat_idx).view(bsz, n_max, k, self.heads, self.head_dim)
        he = self.lin_e(edge_emb).view(bsz, n_max, k, self.heads, self.head_dim)

        att_in = F.leaky_relu(hl + hr_nb + he, negative_slope=0.2)
        logits = (att_in * self.attn_vec.view(1, 1, 1, self.heads, self.head_dim)).sum(dim=-1)
        logits = logits.masked_fill(~knn_valid.unsqueeze(-1), -1e4)

        alpha = F.softmax(logits, dim=2)
        alpha = torch.where(knn_valid.unsqueeze(-1), alpha, torch.zeros_like(alpha))
        alpha = self.drop(alpha)

        msg = (alpha.unsqueeze(-1) * (hr_nb + he)).sum(dim=2).reshape(bsz, n_max, self.dim)
        h = h + self.drop(self.out_proj(msg))
        h = h + self.ffn(self.norm2(h))
        return h


class CharLevelGNN(nn.Module):
    """Stage-2 Character-level Sparse GNN (zero-sync, RMSNorm, torch.compile ready)."""

    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 3,
        heads: int = 4,
        edge_dim: int = 64,
        knn_k: int = 12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.knn_k = knn_k

        self.node_in = nn.Sequential(
            nn.Linear(dim + 64 + 3, dim),
            nn.RMSNorm(dim),
            nn.GELU(),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(10, edge_dim),
            nn.RMSNorm(edge_dim),
            nn.GELU(),
            nn.Linear(edge_dim, edge_dim),
        )
        self.layers = nn.ModuleList(
            [DenseKNNGATv2Layer(dim=dim, heads=heads, edge_dim=edge_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.RMSNorm(dim)

        self.edge_scorer = nn.Sequential(
            nn.Linear(dim * 2 + edge_dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        self.end_of_col_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        self.role_head = nn.Linear(dim, 4)

    def forward(
        self,
        vis_feat: torch.Tensor,
        bboxes: torch.Tensor,
        char_mask: torch.Tensor,
        img_sizes: torch.Tensor,
        char_med_size: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, n_max, _ = bboxes.shape

        knn_idx, knn_valid, edge_attr = build_knn_graph_gpu(
            bboxes, char_mask, img_sizes, k=self.knn_k, char_med_size=char_med_size
        )

        w_img = img_sizes[:, 0:1].clamp(min=1.0).unsqueeze(-1)
        h_img = img_sizes[:, 1:2].clamp(min=1.0).unsqueeze(-1)
        cx = (bboxes[..., 0:1] + bboxes[..., 2:3] * 0.5) / w_img
        cy = (bboxes[..., 1:2] + bboxes[..., 3:4] * 0.5) / h_img
        nw = bboxes[..., 2:3] / w_img
        nh = bboxes[..., 3:4] / h_img
        pos_enc = sincos_box_encoding(torch.cat([cx, cy, nw, nh], dim=-1), num_freqs=8)

        bw = bboxes[..., 2].clamp(min=1.0)
        bh = bboxes[..., 3].clamp(min=1.0)
        med_w, med_h = _branchless_char_scale(bboxes, char_mask, char_med_size)

        rel_size = torch.stack(
            [
                (bw / med_w).clamp(0.1, 5.0),
                (bh / med_h).clamp(0.1, 5.0),
                (bh / bw).clamp(0.1, 10.0),
            ],
            dim=-1,
        )

        node_raw = torch.cat([vis_feat, pos_enc.to(vis_feat.dtype), rel_size.to(vis_feat.dtype)], dim=-1)
        h = self.node_in(node_raw)
        h = h * char_mask.unsqueeze(-1).to(h.dtype)

        edge_emb = self.edge_in(edge_attr.to(vis_feat.dtype))
        for layer in self.layers:
            h = layer(h, knn_idx, knn_valid, edge_emb)
            h = h * char_mask.unsqueeze(-1).to(h.dtype)
        h = self.final_norm(h)

        flat_idx = knn_idx.reshape(bsz, -1).unsqueeze(-1).expand(-1, -1, self.dim)
        h_nb = torch.gather(h, 1, flat_idx).view(bsz, n_max, self.knn_k, self.dim)
        h_src = h.unsqueeze(2).expand(-1, -1, self.knn_k, -1)

        nbr_logits = self.edge_scorer(torch.cat([h_src, h_nb, edge_emb], dim=-1)).squeeze(-1)
        nbr_logits = nbr_logits.masked_fill(~knn_valid, -1e4)
        eoc_logit = self.end_of_col_head(h)

        next_logits = torch.cat([nbr_logits, eoc_logit], dim=-1)
        role_logits = self.role_head(h)

        return {
            "char_h": h,
            "knn_idx": knn_idx,
            "knn_valid": knn_valid,
            "next_logits": next_logits,
            "role_logits": role_logits,
        }
