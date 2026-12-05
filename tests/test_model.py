from __future__ import annotations

import torch

from kuzushiji_det_gnn.config import ModelConfig
from kuzushiji_det_gnn.data.dataset import AspectGroupedBatchSampler, KuzushijiPageDataset, collate_pages
from kuzushiji_det_gnn.data.pseudo_layout import extract_page_graph_annotation
from kuzushiji_det_gnn.engine.train import ModelEMA, _build_optimizer
from kuzushiji_det_gnn.models.decoder import (
    decode_char_chains,
    decode_column_order_beam,
    decode_order_pairwise,
)
from kuzushiji_det_gnn.models.full_model import HybridCompiledDetGNN, KuzushijiDetGNN
from kuzushiji_det_gnn.models.losses import KuzushijiMultiTaskLoss


def _build_small_batch() -> dict:
    bboxes_raw = [
        [180.0, 20.0, 20.0, 24.0],
        [181.0, 50.0, 20.0, 24.0],
        [179.0, 80.0, 20.0, 24.0],
        [120.0, 22.0, 20.0, 24.0],
        [121.0, 52.0, 20.0, 24.0],
        [60.0, 25.0, 20.0, 24.0],
    ]
    rec = {
        "book_id": "test_book",
        "image_id": "p0",
        "width": 256,
        "height": 256,
        "objects": {"bbox": bboxes_raw},
        "columns": {
            "bbox": [[179.0, 20.0, 22.0, 84.0], [120.0, 22.0, 21.0, 54.0], [60.0, 25.0, 20.0, 24.0]],
            "column_id": ["COL0001", "COL0002", "COL0003"],
            "char_ids": [["C0001", "C0002", "C0003"], ["C0004", "C0005"], ["C0006"]],
            "segment_id": ["SEG0001", "SEG0001", "SEG0002"],
        },
        "segments": {
            "bbox": [[120.0, 20.0, 81.0, 84.0], [60.0, 25.0, 20.0, 24.0]],
            "segment_id": ["SEG0001", "SEG0002"],
            "column_ids": [["COL0001", "COL0002"], ["COL0003"]],
        },
    }
    ann = extract_page_graph_annotation(rec)
    entry = {
        "image_id": "p0",
        "book_id": "test_book",
        "image_tensor": torch.randint(0, 255, (3, 256, 256), dtype=torch.uint8),
        "width": 256,
        "height": 256,
        "bboxes": torch.from_numpy(ann.bboxes),
        "char_next": torch.from_numpy(ann.char_next),
        "char_role": torch.from_numpy(ann.char_role),
        "char_col_id": torch.from_numpy(ann.char_col_id),
        "col_bboxes": torch.from_numpy(ann.col_bboxes),
        "col_start_idx": torch.from_numpy(ann.col_start_idx),
        "col_end_idx": torch.from_numpy(ann.col_end_idx),
        "col_seg_id": torch.from_numpy(ann.col_seg_id),
        "has_exact_cols": True,
        "has_segs": True,
    }
    empty_entry = {
        "image_id": "p1_empty",
        "book_id": "test_book",
        "image_tensor": torch.randint(0, 255, (3, 256, 256), dtype=torch.uint8),
        "width": 256,
        "height": 256,
        "bboxes": torch.zeros((0, 4), dtype=torch.float32),
        "char_next": torch.zeros((0,), dtype=torch.long),
        "char_role": torch.zeros((0,), dtype=torch.long),
        "char_col_id": torch.zeros((0,), dtype=torch.long),
        "col_bboxes": torch.zeros((0, 4), dtype=torch.float32),
        "col_start_idx": torch.zeros((0,), dtype=torch.long),
        "col_end_idx": torch.zeros((0,), dtype=torch.long),
        "col_seg_id": torch.zeros((0,), dtype=torch.long),
        "has_exact_cols": False,
        "has_segs": False,
    }
    ds = KuzushijiPageDataset(".", split="val", synthetic_spread_prob=0.0, entries_override=[entry, empty_entry])
    return collate_pages([ds[0], ds[1]], pad_divisor=32, char_bucket_multiple=16, col_bucket_multiple=8)


def test_full_model_forward_backward_ema_and_predict() -> None:
    cfg = ModelConfig(
        backbone_name="resnet18",
        pretrained=False,
        fpn_dim=64,
        knn_k=4,
        char_gnn_layers=2,
        char_gnn_heads=4,
        char_gnn_edge_dim=32,
        col_tf_layers=1,
        col_tf_heads=4,
        det_score_thresh=0.05,
        det_max_objs=20,
    )
    model = KuzushijiDetGNN(cfg)
    hybrid = HybridCompiledDetGNN(model, compile_gnn=False, channels_last_conv=True)
    ema = ModelEMA(model, decay=0.99)
    opt = _build_optimizer(model, lr=1e-3, backbone_lr_scale=0.2, weight_decay=0.01, fused=False)
    criterion = KuzushijiMultiTaskLoss(stride=cfg.det_stride)
    batch = _build_small_batch()

    # Forward + Backward via HybridCompiledDetGNN
    model.train()
    outputs = hybrid(batch, run_gnn=True, box_jitter=0.05)
    assert "col_order_a" in outputs
    losses = criterion(outputs, batch, compute_gnn_loss=True)
    assert torch.isfinite(losses["loss"])
    assert losses["loss"].item() > 0.0
    assert losses["loss_col_pair"].item() > 0.0

    opt.zero_grad(set_to_none=True)
    losses["loss"].backward()
    assert model.det_head.hm_head[-1].weight.grad is not None
    assert model.char_gnn.role_head.weight.grad is not None
    assert model.col_tf.order_q.weight.grad is not None
    opt.step()
    ema.update(model)

    preds = ema.ema.predict(batch["images"], batch["img_sizes"], score_thresh=0.05, beam_width=4)
    assert len(preds) == 2
    assert "ordered_bboxes" in preds[0] and "columns" in preds[0]


def test_decoders_and_aspect_sampler() -> None:
    knn_idx = torch.tensor([[1, 2], [0, 2], [3, 0], [2, 1]], dtype=torch.long)
    knn_valid = torch.ones((4, 2), dtype=torch.bool)
    next_logits = torch.tensor(
        [
            [5.0, -5.0, -5.0],
            [-5.0, -5.0, 5.0],
            [5.0, -5.0, -5.0],
            [-5.0, -5.0, 5.0],
        ],
        dtype=torch.float32,
    )
    assert decode_char_chains(next_logits, knn_idx, knn_valid, n_valid=4) == [[0, 1], [2, 3]]

    # 3 columns with true reading order: [2, 0, 1]
    col_logits = torch.full((4, 4), -5.0)
    col_logits[0, 2] = 5.0
    col_logits[3, 0] = 5.0
    col_logits[1, 1] = 5.0
    col_logits[2, 3] = 5.0

    # Antisymmetric pairwise matrix for [2, 0, 1] (a[i, j] > 0 iff i before j)
    a = torch.zeros((3, 3), dtype=torch.float32)
    a[2, 0] = 5.0; a[0, 2] = -5.0
    a[2, 1] = 5.0; a[1, 2] = -5.0
    a[0, 1] = 5.0; a[1, 0] = -5.0

    assert decode_order_pairwise(a, m_valid=3) == [2, 0, 1]
    assert decode_column_order_beam(col_logits, m_valid=3, beam_width=4, col_order_a=a) == [2, 0, 1]

    # AspectGroupedBatchSampler sanity check
    dummy_entries = [{"width": 1000 if i % 2 == 0 else 2000, "height": 1500, "bboxes": [0] * (i * 10)} for i in range(16)]
    sampler = AspectGroupedBatchSampler(dummy_entries, batch_size=4, group_factor=4, drop_last=True, seed=42)
    batches = list(sampler)
    assert len(batches) == 4
    assert sorted(idx for b in batches for idx in b) == list(range(16))
