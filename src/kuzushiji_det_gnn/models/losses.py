from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kuzushiji_det_gnn.config import LossWeights
from kuzushiji_det_gnn.data.targets import build_centernet_targets_gpu


def centernet_focal_loss(pred_logits: torch.Tensor, gt_hm: torch.Tensor) -> torch.Tensor:
    """Modified penalty-reduced Focal Loss (alpha=2, beta=4) computed in fp32 for bf16 safety."""
    logits = pred_logits.float()
    gt = gt_hm.float()
    prob = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)

    pos_mask = gt.eq(1.0)
    neg_mask = ~pos_mask

    pos_loss = -torch.log(prob) * ((1.0 - prob) ** 2) * pos_mask.float()
    neg_weight = (1.0 - gt).clamp(min=0.0) ** 4
    neg_loss = -torch.log(1.0 - prob) * (prob ** 2) * neg_weight * neg_mask.float()

    num_pos = pos_mask.float().sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def _gather_at_indices(feat_map: torch.Tensor, center_ind: torch.Tensor) -> torch.Tensor:
    """Gather (B, C, H, W) at flattened spatial indices (B, N) -> (B, N, C)."""
    bsz, ch, _, _ = feat_map.shape
    flat = feat_map.view(bsz, ch, -1).permute(0, 2, 1)  # (B, H*W, C)
    idx = center_ind.unsqueeze(-1).expand(-1, -1, ch)
    return torch.gather(flat, 1, idx)


class KuzushijiMultiTaskLoss(nn.Module):
    """Joint multi-task loss for CenterNet-P2 + Stage-2 Char GNN + Stage-3 Column Transformer."""

    def __init__(self, weights: LossWeights | None = None, stride: int = 4) -> None:
        super().__init__()
        self.w = weights or LossWeights()
        self.stride = stride

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        compute_gnn_loss: bool = True,
    ) -> dict[str, torch.Tensor]:
        hm_logits = outputs["hm_logits"]
        pred_wh = outputs["wh"]
        pred_off = outputs["off"]
        _, _, fh, fw = hm_logits.shape

        bboxes = batch["bboxes"]
        char_mask = batch["char_mask"]

        # 1. Detection losses (vectorized GPU target generation)
        det_tgts = build_centernet_targets_gpu(bboxes, char_mask, fh, fw, stride=self.stride)
        l_hm = centernet_focal_loss(hm_logits, det_tgts["heatmap"])

        num_chars = char_mask.float().sum().clamp(min=1.0)
        if char_mask.any():
            pred_wh_at = _gather_at_indices(pred_wh.float(), det_tgts["center_ind"])
            pred_off_at = _gather_at_indices(pred_off.float(), det_tgts["center_ind"])
            mask_f = char_mask.unsqueeze(-1).float()
            l_wh = (F.l1_loss(pred_wh_at, det_tgts["wh_target"], reduction="none") * mask_f).sum() / (num_chars * 2.0)
            l_off = (F.l1_loss(pred_off_at, det_tgts["off_target"], reduction="none") * mask_f).sum() / (num_chars * 2.0)
        else:
            l_wh = hm_logits.new_zeros(())
            l_off = hm_logits.new_zeros(())

        zero = hm_logits.new_zeros(())
        l_char_next = zero
        l_char_role = zero
        l_col_next = zero
        l_seg = zero

        if compute_gnn_loss and "next_logits" in outputs and char_mask.any():
            # 2. Stage-2 Char Next-Pointer loss (K neighbors + index K = END_OF_COL)
            next_logits = outputs["next_logits"].float()  # (B, N, K+1)
            knn_idx = outputs["knn_idx"]  # (B, N, K)
            knn_valid = outputs["knn_valid"]  # (B, N, K)
            gt_next = batch["char_next"]  # (B, N) in {-1, 0..N-1}
            bsz, n_max, k = knn_idx.shape

            # Match gt_next against the K neighbors; -1 maps to class K (END_OF_COL)
            matches = (knn_idx == gt_next.unsqueeze(-1)) & knn_valid  # (B, N, K)
            has_match = matches.any(dim=-1)
            matched_pos = matches.float().argmax(dim=-1)

            target_cls = torch.full((bsz, n_max), -100, device=next_logits.device, dtype=torch.long)
            is_eoc = (gt_next == -1) & char_mask
            target_cls = torch.where(is_eoc, torch.full_like(target_cls, k), target_cls)
            target_cls = torch.where(has_match & char_mask & (~is_eoc), matched_pos, target_cls)

            # Weight pseudo-column pages by col_weight (e.g., 0.5x vs 1.0x for exact columns)
            per_char_ce = F.cross_entropy(
                next_logits.reshape(-1, k + 1),
                target_cls.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(bsz, n_max)
            valid_next = target_cls != -100
            if valid_next.any():
                cw = batch["col_weight"].unsqueeze(-1).expand_as(per_char_ce)
                l_char_next = (per_char_ce * cw * valid_next.float()).sum() / (cw * valid_next.float()).sum().clamp(min=1.0)

            # 3. Stage-2 Char Role auxiliary loss
            role_logits = outputs["role_logits"].float()
            gt_role = batch["char_role"]
            valid_role = (gt_role != -100) & char_mask
            if valid_role.any():
                l_char_role = F.cross_entropy(
                    role_logits.reshape(-1, 4),
                    torch.where(valid_role, gt_role, torch.full_like(gt_role, -100)).reshape(-1),
                    ignore_index=-100,
                )

            # 4. Stage-3 Column Next-Pointer loss (reading order: BOS -> 0 -> 1 -> ... -> M-1 -> EOS)
            col_trans_logits = outputs["col_trans_logits"].float()  # (B, M+1, M+1)
            col_mask = batch["col_mask"]  # (B, M)
            m_max = col_mask.shape[1]

            col_targets = torch.full((bsz, m_max + 1), -100, device=col_trans_logits.device, dtype=torch.long)
            for b in range(bsz):
                m_b = int(col_mask[b].sum().item())
                if m_b == 0:
                    continue
                # BOS (row 0) -> col 0
                col_targets[b, 0] = 0
                # col c (row c+1) -> col c+1 for c < m_b - 1, and col m_b-1 -> EOS (target m_max)
                for c in range(m_b - 1):
                    col_targets[b, c + 1] = c + 1
                col_targets[b, m_b] = m_max

            per_col_ce = F.cross_entropy(
                col_trans_logits.reshape(-1, m_max + 1),
                col_targets.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(bsz, m_max + 1)
            valid_col_t = col_targets != -100
            if valid_col_t.any():
                cw_col = batch["col_weight"].unsqueeze(-1).expand_as(per_col_ce)
                l_col_next = (per_col_ce * cw_col * valid_col_t.float()).sum() / (
                    cw_col * valid_col_t.float()
                ).sum().clamp(min=1.0)

            # 5. Stage-3 Same-Segment auxiliary loss (masked to pages with `segments`)
            has_segs = batch["has_segs"]
            if has_segs.any():
                seg_logits = outputs["seg_logits"].float()  # (B, M, M)
                col_seg_id = batch["col_seg_id"]  # (B, M)
                valid_pair = (
                    has_segs[:, None, None]
                    & col_mask[:, :, None]
                    & col_mask[:, None, :]
                    & (col_seg_id[:, :, None] >= 0)
                    & (col_seg_id[:, None, :] >= 0)
                )
                eye = torch.eye(m_max, device=seg_logits.device, dtype=torch.bool).unsqueeze(0)
                valid_pair = valid_pair & (~eye)
                if valid_pair.any():
                    same_seg = (col_seg_id[:, :, None] == col_seg_id[:, None, :]).float()
                    bce = F.binary_cross_entropy_with_logits(seg_logits, same_seg, reduction="none")
                    l_seg = (bce * valid_pair.float()).sum() / valid_pair.float().sum().clamp(min=1.0)

        total = (
            self.w.det_hm * l_hm
            + self.w.det_wh * l_wh
            + self.w.det_off * l_off
            + self.w.char_next * l_char_next
            + self.w.char_role * l_char_role
            + self.w.col_next * l_col_next
            + self.w.seg_pair * l_seg
        )

        return {
            "loss": total,
            "loss_hm": l_hm.detach(),
            "loss_wh": l_wh.detach(),
            "loss_off": l_off.detach(),
            "loss_char_next": l_char_next.detach(),
            "loss_char_role": l_char_role.detach(),
            "loss_col_next": l_col_next.detach(),
            "loss_seg": l_seg.detach(),
        }
