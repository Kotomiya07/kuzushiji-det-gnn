from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from kuzushiji_det_gnn.config import ModelConfig

from .backbone import FPNBackbone
from .char_gnn import CharLevelGNN
from .col_transformer import ColumnOrderTransformer, ColumnPooling
from .decoder import decode_char_chains, decode_column_order_beam
from .detector import CenterNetP2Head, RoIFeatureExtractor, decode_centernet_peaks


def _jitter_boxes(
    bboxes: torch.Tensor,
    char_mask: torch.Tensor,
    img_sizes: torch.Tensor,
    jitter: float = 0.08,
) -> torch.Tensor:
    """Apply slight box jitter during GNN training to match inference-time detector noise."""
    if jitter <= 0.0:
        return bboxes
    noise = (torch.rand_like(bboxes) * 2.0 - 1.0) * jitter
    w = bboxes[..., 2].clamp(min=1.0)
    h = bboxes[..., 3].clamp(min=1.0)
    out = bboxes.clone()
    out[..., 0] = (bboxes[..., 0] + noise[..., 0] * w).clamp(min=0.0)
    out[..., 1] = (bboxes[..., 1] + noise[..., 1] * h).clamp(min=0.0)
    out[..., 2] = (w * (1.0 + noise[..., 2])).clamp(min=2.0)
    out[..., 3] = (h * (1.0 + noise[..., 3])).clamp(min=2.0)
    max_w = img_sizes[:, 0:1].unsqueeze(-1)
    max_h = img_sizes[:, 1:2].unsqueeze(-1)
    out[..., 0] = torch.minimum(out[..., 0], (max_w - 2.0).squeeze(-1))
    out[..., 1] = torch.minimum(out[..., 1], (max_h - 2.0).squeeze(-1))
    return out * char_mask.unsqueeze(-1).float()


class KuzushijiDetGNN(nn.Module):
    """End-to-End CenterNet-P2 + 2-Tier Hierarchical GNN (Char k-NN GATv2 -> Col Graph Transformer)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.backbone = FPNBackbone(
            backbone_name=cfg.backbone_name,
            pretrained=cfg.pretrained,
            fpn_dim=cfg.fpn_dim,
        )
        self.det_head = CenterNetP2Head(in_dim=cfg.fpn_dim)
        self.roi_extractor = RoIFeatureExtractor(
            in_dim=cfg.fpn_dim,
            out_dim=cfg.fpn_dim,
            output_size=cfg.roi_output_size,
            stride=cfg.det_stride,
        )
        self.char_gnn = CharLevelGNN(
            dim=cfg.fpn_dim,
            num_layers=cfg.char_gnn_layers,
            heads=cfg.char_gnn_heads,
            edge_dim=cfg.char_gnn_edge_dim,
            knn_k=cfg.knn_k,
            dropout=cfg.dropout,
        )
        self.col_pool = ColumnPooling(dim=cfg.fpn_dim)
        self.col_tf = ColumnOrderTransformer(
            dim=cfg.fpn_dim,
            num_layers=cfg.col_tf_layers,
            heads=cfg.col_tf_heads,
            dropout=cfg.dropout,
        )

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        run_gnn: bool = True,
        box_jitter: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Training forward pass (shared encoder -> CenterNet -> Stage-2 Char GNN -> Stage-3 Col TF)."""
        feat = self.backbone(batch["images"])  # (B, D, H/4, W/4)
        det_out = self.det_head(feat)

        outputs: dict[str, torch.Tensor] = dict(det_out)
        if not run_gnn:
            return outputs

        bboxes = batch["bboxes"]
        char_mask = batch["char_mask"]
        img_sizes = batch["img_sizes"]

        gnn_boxes = _jitter_boxes(bboxes, char_mask, img_sizes, jitter=box_jitter) if self.training else bboxes
        vis_feat = self.roi_extractor(feat, gnn_boxes, char_mask)

        char_out = self.char_gnn(vis_feat, gnn_boxes, char_mask, img_sizes)
        outputs.update(char_out)

        col_h, col_start_xy, col_end_xy, col_mean_size = self.col_pool(
            char_h=char_out["char_h"],
            bboxes=gnn_boxes,
            char_mask=char_mask,
            char_col_id=batch["char_col_id"],
            col_bboxes=batch["col_bboxes"],
            col_mask=batch["col_mask"],
            col_start_idx=batch["col_start_idx"],
            col_end_idx=batch["col_end_idx"],
            img_sizes=img_sizes,
        )
        col_out = self.col_tf(
            col_h=col_h,
            col_bboxes=batch["col_bboxes"],
            col_mask=batch["col_mask"],
            col_start_xy=col_start_xy,
            col_end_xy=col_end_xy,
            col_mean_size=col_mean_size,
            img_sizes=img_sizes,
        )
        outputs.update(col_out)
        return outputs

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        img_sizes: torch.Tensor,
        score_thresh: float | None = None,
        beam_width: int | None = None,
    ) -> list[dict[str, Any]]:
        """Full End-to-End Inference: Page Image -> Detected Boxes Sorted in Reading Order."""
        self.eval()
        thresh = self.cfg.det_score_thresh if score_thresh is None else score_thresh
        bw = self.cfg.beam_width if beam_width is None else beam_width

        feat = self.backbone(images)
        det_out = self.det_head(feat)

        pred_boxes, pred_scores, pred_mask = decode_centernet_peaks(
            hm_logits=det_out["hm_logits"],
            wh=det_out["wh"],
            off=det_out["off"],
            img_sizes=img_sizes,
            stride=self.cfg.det_stride,
            score_thresh=thresh,
            max_objs=self.cfg.det_max_objs,
            nms_iou=self.cfg.det_nms_iou,
        )

        vis_feat = self.roi_extractor(feat, pred_boxes, pred_mask)
        char_out = self.char_gnn(vis_feat, pred_boxes, pred_mask, img_sizes)

        bsz = images.shape[0]
        device = images.device
        results: list[dict[str, Any]] = []

        # Decode Stage-2 chains per page, then batch Stage-3 column ordering
        page_chains: list[list[list[int]]] = []
        max_m = 1
        for b in range(bsz):
            n_b = int(pred_mask[b].sum().item())
            chains = decode_char_chains(
                char_out["next_logits"][b],
                char_out["knn_idx"][b],
                char_out["knn_valid"][b],
                n_valid=n_b,
            )
            page_chains.append(chains)
            max_m = max(max_m, len(chains))

        # Assemble column tensors for Stage-3
        n_max = pred_boxes.shape[1]
        char_col_id = torch.full((bsz, n_max), -1, device=device, dtype=torch.long)
        col_bboxes = torch.zeros((bsz, max_m, 4), device=device, dtype=torch.float32)
        col_mask = torch.zeros((bsz, max_m), device=device, dtype=torch.bool)
        col_start_idx = torch.zeros((bsz, max_m), device=device, dtype=torch.long)
        col_end_idx = torch.zeros((bsz, max_m), device=device, dtype=torch.long)

        for b, chains in enumerate(page_chains):
            for m, ch in enumerate(chains):
                col_mask[b, m] = True
                col_start_idx[b, m] = ch[0]
                col_end_idx[b, m] = ch[-1]
                for c_idx in ch:
                    char_col_id[b, c_idx] = m
                cb = pred_boxes[b, ch]
                x1 = cb[:, 0].min()
                y1 = cb[:, 1].min()
                x2 = (cb[:, 0] + cb[:, 2]).max()
                y2 = (cb[:, 1] + cb[:, 3]).max()
                col_bboxes[b, m] = torch.stack([x1, y1, (x2 - x1).clamp(min=1.0), (y2 - y1).clamp(min=1.0)])

        col_h, col_start_xy, col_end_xy, col_mean_size = self.col_pool(
            char_h=char_out["char_h"],
            bboxes=pred_boxes,
            char_mask=pred_mask,
            char_col_id=char_col_id,
            col_bboxes=col_bboxes,
            col_mask=col_mask,
            col_start_idx=col_start_idx,
            col_end_idx=col_end_idx,
            img_sizes=img_sizes,
        )
        col_out = self.col_tf(
            col_h=col_h,
            col_bboxes=col_bboxes,
            col_mask=col_mask,
            col_start_xy=col_start_xy,
            col_end_xy=col_end_xy,
            col_mean_size=col_mean_size,
            img_sizes=img_sizes,
        )

        for b, chains in enumerate(page_chains):
            m_b = len(chains)
            if m_b == 0:
                results.append({"ordered_bboxes": [], "ordered_scores": [], "columns": []})
                continue
            col_order = decode_column_order_beam(col_out["col_trans_logits"][b], m_valid=m_b, beam_width=bw)
            ordered_char_idxs: list[int] = []
            ordered_cols: list[list[int]] = []
            cursor = 0
            for m_idx in col_order:
                ch = chains[m_idx]
                ordered_char_idxs.extend(ch)
                ordered_cols.append(list(range(cursor, cursor + len(ch))))
                cursor += len(ch)

            boxes_np = pred_boxes[b, ordered_char_idxs].cpu().numpy().tolist()
            scores_np = pred_scores[b, ordered_char_idxs].cpu().numpy().tolist()
            results.append(
                {
                    "ordered_bboxes": boxes_np,
                    "ordered_scores": scores_np,
                    "columns": ordered_cols,
                }
            )

        return results
