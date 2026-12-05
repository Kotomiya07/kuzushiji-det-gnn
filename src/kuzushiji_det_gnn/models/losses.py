from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kuzushiji_det_gnn.config import LossWeights
from kuzushiji_det_gnn.data.targets import build_centernet_targets_gpu


def centernet_focal_loss(pred_logits: torch.Tensor, gt_hm: torch.Tensor) -> torch.Tensor:
    """Modified penalty-reduced Focal Loss (alpha=2, beta=4) in fp32 for bf16 safety."""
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
    flat = feat_map.view(bsz, ch, -1).permute(0, 2, 1)
    idx = center_ind.unsqueeze(-1).expand(-1, -1, ch)
    return torch.gather(flat, 1, idx)


class KuzushijiMultiTaskLoss(nn.Module):
    """Zero-sync multi-task loss (zero `.any()` / `.item()` GPU->CPU stalls)."""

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

        # 1. Detection losses (fully branchless, zero GPU->CPU sync)
        det_tgts = build_centernet_targets_gpu(bboxes, char_mask, fh, fw, stride=self.stride)
        l_hm = centernet_focal_loss(hm_logits, det_tgts["heatmap"])

        num_chars = char_mask.float().sum().clamp(min=1.0)
        pred_wh_at = _gather_at_indices(pred_wh.float(), det_tgts["center_ind"])
        pred_off_at = _gather_at_indices(pred_off.float(), det_tgts["center_ind"])
        mask_f = char_mask.unsqueeze(-1).float()
        l_wh = (F.l1_loss(pred_wh_at, det_tgts["wh_target"], reduction="none") * mask_f).sum() / (num_chars * 2.0)
        l_off = (F.l1_loss(pred_off_at, det_tgts["off_target"], reduction="none") * mask_f).sum() / (num_chars * 2.0)

        zero = hm_logits.new_zeros(())
        l_char_next = zero
        l_char_role = zero
        l_col_next = zero
        l_col_pair = zero
        l_seg = zero

        if compute_gnn_loss and "next_logits" in outputs:
            # 2. Stage-2 Char Next-Pointer loss (branchless)
            next_logits = outputs["next_logits"].float()  # (B, N, K+1)
            knn_idx = outputs["knn_idx"]
            knn_valid = outputs["knn_valid"]
            gt_next = batch["char_next"]
            bsz, n_max, k = knn_idx.shape

            matches = (knn_idx == gt_next.unsqueeze(-1)) & knn_valid
            has_match = matches.any(dim=-1)
            matched_pos = matches.float().argmax(dim=-1)

            target_cls = torch.full((bsz, n_max), -100, device=next_logits.device, dtype=torch.long)
            is_eoc = (gt_next == -1) & char_mask
            target_cls = torch.where(is_eoc, torch.full_like(target_cls, k), target_cls)
            target_cls = torch.where(has_match & char_mask & (~is_eoc), matched_pos, target_cls)

            per_char_ce = F.cross_entropy(
                next_logits.reshape(-1, k + 1),
                target_cls.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(bsz, n_max)
            valid_next_f = (target_cls != -100).float()
            cw = batch["col_weight"].unsqueeze(-1).expand_as(per_char_ce)
            l_char_next = (per_char_ce * cw * valid_next_f).sum() / (cw * valid_next_f).sum().clamp(min=1.0)

            # 3. Stage-2 Char Role auxiliary loss (branchless)
            role_logits = outputs["role_logits"].float()
            gt_role = batch["char_role"]
            valid_role = (gt_role != -100) & char_mask
            role_tgt = torch.where(valid_role, gt_role, torch.full_like(gt_role, -100))
            per_role_ce = F.cross_entropy(
                role_logits.reshape(-1, 4),
                role_tgt.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(bsz, n_max)
            l_char_role = (per_role_ce * valid_role.float()).sum() / valid_role.float().sum().clamp(min=1.0)

            # 4. Stage-3 Column Next-Pointer loss using CPU-precomputed `col_targets` (zero sync!)
            col_trans_logits = outputs["col_trans_logits"].float()  # (B, M+1, M+1)
            col_targets = batch["col_targets"]  # (B, M+1)
            m_max = batch["col_mask"].shape[1]

            per_col_ce = F.cross_entropy(
                col_trans_logits.reshape(-1, m_max + 1),
                col_targets.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(bsz, m_max + 1)
            valid_col_t_f = (col_targets != -100).float()
            cw_col = batch["col_weight"].unsqueeze(-1).expand_as(per_col_ce)
            l_col_next = (per_col_ce * cw_col * valid_col_t_f).sum() / (cw_col * valid_col_t_f).sum().clamp(min=1.0)

            # 5. Stage-3 Antisymmetric Global Pairwise Ordering loss (sumi-ocr OrderNet style)
            col_mask = batch["col_mask"]
            col_rank = batch["col_rank"]  # (B, M), -1 for padding
            eye = torch.eye(m_max, device=col_trans_logits.device, dtype=torch.bool).unsqueeze(0)
            pair_valid = (
                col_mask[:, :, None]
                & col_mask[:, None, :]
                & (~eye)
                & (col_rank[:, :, None] >= 0)
                & (col_rank[:, None, :] >= 0)
            )
            if "col_order_a" in outputs:
                col_order_a = outputs["col_order_a"].float()
                target_a = (col_rank[:, :, None] < col_rank[:, None, :]).float()
                pair_bce = F.binary_cross_entropy_with_logits(col_order_a, target_a, reduction="none")
                cw_pair = batch["col_weight"][:, None, None].expand_as(pair_bce) * pair_valid.float()
                l_col_pair = (pair_bce * cw_pair).sum() / cw_pair.sum().clamp(min=1.0)

            # 6. Stage-3 Symmetric Same-Segment auxiliary loss (masked, branchless)
            has_segs = batch["has_segs"]
            col_seg_id = batch["col_seg_id"]
            seg_logits = outputs["seg_logits"].float()
            seg_valid = (
                has_segs[:, None, None]
                & pair_valid
                & (col_seg_id[:, :, None] >= 0)
                & (col_seg_id[:, None, :] >= 0)
            )
            same_seg = (col_seg_id[:, :, None] == col_seg_id[:, None, :]).float()
            seg_bce = F.binary_cross_entropy_with_logits(seg_logits, same_seg, reduction="none")
            l_seg = (seg_bce * seg_valid.float()).sum() / seg_valid.float().sum().clamp(min=1.0)

        total = (
            self.w.det_hm * l_hm
            + self.w.det_wh * l_wh
            + self.w.det_off * l_off
            + self.w.char_next * l_char_next
            + self.w.char_role * l_char_role
            + self.w.col_next * l_col_next
            + self.w.col_pair_order * l_col_pair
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
            "loss_col_pair": l_col_pair.detach(),
            "loss_seg": l_seg.detach(),
        }
