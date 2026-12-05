from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .char_gnn import sincos_box_encoding


class ColumnPooling(nn.Module):
    """Aggregate character features into column nodes (AttnPool + start/end + geometry)."""

    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.dim = dim
        self.attn_score = nn.Linear(dim, 1)
        # [attn_pool(dim), h_start(dim), h_end(dim), pos_enc(64), log_len(1), mean_size(2)]
        self.proj = nn.Sequential(
            nn.Linear(dim * 3 + 64 + 3, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

    def forward(
        self,
        char_h: torch.Tensor,
        bboxes: torch.Tensor,
        char_mask: torch.Tensor,
        char_col_id: torch.Tensor,
        col_bboxes: torch.Tensor,
        col_mask: torch.Tensor,
        col_start_idx: torch.Tensor,
        col_end_idx: torch.Tensor,
        img_sizes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
            col_h: (B, M, D)
            col_start_xy: (B, M, 2) center of first char in column
            col_end_xy: (B, M, 2) center of last char in column
            col_mean_size: (B, M, 2) mean (w, h) of chars in column
        """
        bsz, n_max, dim = char_h.shape
        m_max = col_bboxes.shape[1]
        device = char_h.device

        # Membership mask: (B, M, N)
        col_ids_grid = torch.arange(m_max, device=device).view(1, m_max, 1)
        member_mask = (char_col_id.unsqueeze(1) == col_ids_grid) & char_mask.unsqueeze(1) & col_mask.unsqueeze(-1)

        # Masked Attention Pooling over characters belonging to each column
        raw_scores = self.attn_score(char_h).squeeze(-1)  # (B, N)
        scores = raw_scores.unsqueeze(1).expand(-1, m_max, -1)
        scores = scores.masked_fill(~member_mask, -1e4)
        weights = F.softmax(scores, dim=-1)
        weights = torch.where(member_mask, weights, torch.zeros_like(weights))
        attn_pool = torch.bmm(weights.to(char_h.dtype), char_h)  # (B, M, D)

        # Explicit start & end character features
        start_safe = col_start_idx.clamp(0, max(0, n_max - 1))
        end_safe = col_end_idx.clamp(0, max(0, n_max - 1))
        h_start = torch.gather(char_h, 1, start_safe.unsqueeze(-1).expand(-1, -1, dim))
        h_end = torch.gather(char_h, 1, end_safe.unsqueeze(-1).expand(-1, -1, dim))

        # Start / end char centers for Stage-3 end-to-start edge features
        cx = bboxes[..., 0] + bboxes[..., 2] * 0.5
        cy = bboxes[..., 1] + bboxes[..., 3] * 0.5
        char_xy = torch.stack([cx, cy], dim=-1)  # (B, N, 2)
        col_start_xy = torch.gather(char_xy, 1, start_safe.unsqueeze(-1).expand(-1, -1, 2))
        col_end_xy = torch.gather(char_xy, 1, end_safe.unsqueeze(-1).expand(-1, -1, 2))

        # Column char count & mean char size
        member_f = member_mask.float()
        col_len = member_f.sum(dim=-1).clamp(min=1.0)  # (B, M)
        char_wh = bboxes[..., 2:4].clamp(min=1.0)  # (B, N, 2)
        col_mean_size = torch.bmm(member_f, char_wh) / col_len.unsqueeze(-1)  # (B, M, 2)

        # Normalize column geometry
        w_img = img_sizes[:, 0:1].clamp(min=1.0).unsqueeze(-1)
        h_img = img_sizes[:, 1:2].clamp(min=1.0).unsqueeze(-1)
        col_cx = (col_bboxes[..., 0:1] + col_bboxes[..., 2:3] * 0.5) / w_img
        col_cy = (col_bboxes[..., 1:2] + col_bboxes[..., 3:4] * 0.5) / h_img
        col_nw = col_bboxes[..., 2:3] / w_img
        col_nh = col_bboxes[..., 3:4] / h_img
        pos_enc = sincos_box_encoding(torch.cat([col_cx, col_cy, col_nw, col_nh], dim=-1), num_freqs=8)

        page_med_w = col_mean_size[..., 0].mean(dim=1, keepdim=True).clamp(min=1.0)
        page_med_h = col_mean_size[..., 1].mean(dim=1, keepdim=True).clamp(min=1.0)
        rel_mean_w = (col_mean_size[..., 0] / page_med_w).clamp(0.1, 5.0).unsqueeze(-1)
        rel_mean_h = (col_mean_size[..., 1] / page_med_h).clamp(0.1, 5.0).unsqueeze(-1)
        log_len = torch.log1p(col_len).unsqueeze(-1)

        col_in = torch.cat(
            [
                attn_pool,
                h_start,
                h_end,
                pos_enc.to(char_h.dtype),
                log_len.to(char_h.dtype),
                rel_mean_w.to(char_h.dtype),
                rel_mean_h.to(char_h.dtype),
            ],
            dim=-1,
        )
        col_h = self.proj(col_in) * col_mask.unsqueeze(-1).to(char_h.dtype)
        return col_h, col_start_xy, col_end_xy, col_mean_size


class EdgeBiasedGraphTransformerLayer(nn.Module):
    """Full-graph Graph Transformer layer using PyTorch native SDPA with edge attention bias."""

    def __init__(self, dim: int = 256, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        """Args:
            x: (B, L, D) where L = M + 2 (BOS, col_0..col_{M-1}, EOS)
            attn_bias: (B, H, L, L) additive attention bias (masked positions set to -1e4)
        """
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, head_dim)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias.to(q.dtype),
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.dim)
        x = x + self.drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class ColumnOrderTransformer(nn.Module):
    """Stage-3 Full-graph Transformer for column reading order & segment grouping."""

    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads

        self.bos_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.eos_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        # Pairwise column geometric features (8 dims) -> per-head attention bias
        self.edge_bias_mlp = nn.Sequential(
            nn.Linear(8, 32),
            nn.GELU(),
            nn.Linear(32, heads),
        )
        self.layers = nn.ModuleList(
            [EdgeBiasedGraphTransformerLayer(dim=dim, heads=heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(dim)

        # Biaffine next-column pointer head: {BOS, col_0..M-1} -> {col_0..M-1, EOS}
        self.src_proj = nn.Linear(dim, dim)
        self.tgt_proj = nn.Linear(dim, dim)
        self.pair_edge_score = nn.Sequential(
            nn.Linear(8, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        # Auxiliary same-segment classifier (for pages with `segments`)
        self.seg_head = nn.Sequential(
            nn.Linear(dim * 2 + 8, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )

    @staticmethod
    def _compute_col_pair_features(
        col_bboxes: torch.Tensor,
        col_start_xy: torch.Tensor,
        col_end_xy: torch.Tensor,
        col_mean_size: torch.Tensor,
        img_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """Compute (B, M, M, 8) geometric features between all column pairs (m -> n)."""
        w_img = img_sizes[:, 0:1].clamp(min=1.0).unsqueeze(-1)  # (B, 1, 1)
        h_img = img_sizes[:, 1:2].clamp(min=1.0).unsqueeze(-1)

        # End of col m -> Start of col n
        dx_es = (col_start_xy[:, None, :, 0] - col_end_xy[:, :, None, 0]) / w_img
        dy_es = (col_start_xy[:, None, :, 1] - col_end_xy[:, :, None, 1]) / h_img

        # Center-to-center delta
        ccx = col_bboxes[..., 0] + col_bboxes[..., 2] * 0.5
        ccy = col_bboxes[..., 1] + col_bboxes[..., 3] * 0.5
        dx_cc = (ccx[:, None, :] - ccx[:, :, None]) / w_img
        dy_cc = (ccy[:, None, :] - ccy[:, :, None]) / h_img

        # 1D horizontal & vertical overlap
        x1 = col_bboxes[..., 0]
        x2 = x1 + col_bboxes[..., 2].clamp(min=1.0)
        y1 = col_bboxes[..., 1]
        y2 = y1 + col_bboxes[..., 3].clamp(min=1.0)

        ix = (torch.minimum(x2[:, :, None], x2[:, None, :]) - torch.maximum(x1[:, :, None], x1[:, None, :])).clamp(min=0.0)
        ux = (torch.maximum(x2[:, :, None], x2[:, None, :]) - torch.minimum(x1[:, :, None], x1[:, None, :])).clamp(min=1e-4)
        iy = (torch.minimum(y2[:, :, None], y2[:, None, :]) - torch.maximum(y1[:, :, None], y1[:, None, :])).clamp(min=0.0)
        uy = (torch.maximum(y2[:, :, None], y2[:, None, :]) - torch.minimum(y1[:, :, None], y1[:, None, :])).clamp(min=1e-4)
        x_iou = ix / ux
        y_iou = iy / uy

        # Log char size ratios (critical for warigaki / heading transitions)
        mw = col_mean_size[..., 0].clamp(min=1.0)
        mh = col_mean_size[..., 1].clamp(min=1.0)
        log_wr = torch.log(mw[:, None, :] / mw[:, :, None]).clamp(-3.0, 3.0)
        log_hr = torch.log(mh[:, None, :] / mh[:, :, None]).clamp(-3.0, 3.0)

        return torch.stack([dx_es, dy_es, dx_cc, dy_cc, x_iou, y_iou, log_wr, log_hr], dim=-1)

    def forward(
        self,
        col_h: torch.Tensor,
        col_bboxes: torch.Tensor,
        col_mask: torch.Tensor,
        col_start_xy: torch.Tensor,
        col_end_xy: torch.Tensor,
        col_mean_size: torch.Tensor,
        img_sizes: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, m_max, _ = col_h.shape
        device = col_h.device

        pair_feat = self._compute_col_pair_features(
            col_bboxes, col_start_xy, col_end_xy, col_mean_size, img_sizes
        ).to(col_h.dtype)  # (B, M, M, 8)

        # Build sequence [BOS, col_0..col_{M-1}, EOS] of length L = M + 2
        bos = self.bos_token.expand(bsz, 1, -1).to(col_h.dtype)
        eos = self.eos_token.expand(bsz, 1, -1).to(col_h.dtype)
        seq = torch.cat([bos, col_h, eos], dim=1)  # (B, M+2, D)

        seq_len = m_max + 2
        valid_seq = torch.cat(
            [
                torch.ones((bsz, 1), device=device, dtype=torch.bool),
                col_mask,
                torch.ones((bsz, 1), device=device, dtype=torch.bool),
            ],
            dim=1,
        )  # (B, M+2)

        # Build additive attention bias (B, H, M+2, M+2)
        attn_bias = torch.zeros((bsz, self.heads, seq_len, seq_len), device=device, dtype=col_h.dtype)
        col_bias = self.edge_bias_mlp(pair_feat).permute(0, 3, 1, 2)  # (B, H, M, M)
        attn_bias[:, :, 1 : m_max + 1, 1 : m_max + 1] = col_bias
        # Mask invalid keys
        key_invalid = ~valid_seq[:, None, None, :]  # (B, 1, 1, M+2)
        attn_bias = attn_bias.masked_fill(key_invalid, -1e4)

        for layer in self.layers:
            seq = layer(seq, attn_bias)
        seq = self.final_norm(seq)

        # Sources: [BOS, col_0..col_{M-1}] -> indices 0..M (length M+1)
        # Targets: [col_0..col_{M-1}, EOS] -> indices 1..M+1 (length M+1)
        src_h = self.src_proj(seq[:, : m_max + 1, :])  # (B, M+1, D)
        tgt_h = self.tgt_proj(seq[:, 1 : m_max + 2, :])  # (B, M+1, D)
        trans_logits = torch.bmm(src_h, tgt_h.transpose(1, 2)) / (self.dim ** 0.5)  # (B, M+1, M+1)

        # Add direct pairwise geometric shortcut for col->col transitions (rows 1..M, cols 0..M-1)
        geo_shortcut = self.pair_edge_score(pair_feat).squeeze(-1)  # (B, M, M)
        trans_logits[:, 1:, :m_max] = trans_logits[:, 1:, :m_max] + geo_shortcut

        # Mask self-transitions (col m -> col m), BOS -> EOS on non-empty pages, and padded columns
        diag_eye = torch.eye(m_max, device=device, dtype=torch.bool).unsqueeze(0)
        trans_logits[:, 1:, :m_max] = trans_logits[:, 1:, :m_max].masked_fill(diag_eye, -1e4)
        # Mask padded column targets (cols 0..M-1)
        trans_logits[:, :, :m_max] = trans_logits[:, :, :m_max].masked_fill(~col_mask.unsqueeze(1), -1e4)
        # Disallow BOS -> EOS when page has >=1 column
        has_any_col = col_mask.any(dim=1)
        trans_logits[:, 0, m_max] = torch.where(
            has_any_col, torch.full_like(trans_logits[:, 0, m_max], -1e4), trans_logits[:, 0, m_max]
        )

        # Auxiliary same-segment logits: (B, M, M)
        col_out = seq[:, 1 : m_max + 1, :]
        ci = col_out.unsqueeze(2).expand(-1, -1, m_max, -1)
        cj = col_out.unsqueeze(1).expand(-1, m_max, -1, -1)
        seg_logits = self.seg_head(torch.cat([ci, cj, pair_feat], dim=-1)).squeeze(-1)

        return {
            "col_trans_logits": trans_logits,  # (B, M+1, M+1)
            "seg_logits": seg_logits,  # (B, M, M)
        }
