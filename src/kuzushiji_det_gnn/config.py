from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    dataset_name: str = "Kotomiya07/kuzushiji-dataset-coco"
    cache_dir: str = "cache/kuzushiji_1536"
    long_side: int = 1536
    pad_divisor: int = 32
    val_books: int = 5
    test_books: int = 5
    split_seed: int = 42
    synthetic_spread_prob: float = 0.25
    pseudo_col_loss_weight: float = 0.5
    num_workers: int = 6
    prefetch_factor: int = 4
    char_bucket_multiple: int = 64
    col_bucket_multiple: int = 16
    max_chars: int = 1280
    max_cols: int = 128
    use_aspect_grouped_sampler: bool = True
    sampler_group_factor: int = 32


@dataclass
class ModelConfig:
    backbone_name: str = "convnext_small.fb_in22k_ft_in1k_384"
    pretrained: bool = True
    fpn_dim: int = 256
    det_stride: int = 4
    roi_output_size: int = 3
    knn_k: int = 12
    char_gnn_layers: int = 3
    char_gnn_heads: int = 4
    char_gnn_edge_dim: int = 64
    col_tf_layers: int = 2
    col_tf_heads: int = 4
    dropout: float = 0.1
    det_score_thresh: float = 0.30
    det_max_objs: int = 700
    det_nms_iou: float = 0.45
    beam_width: int = 8


@dataclass
class LossWeights:
    det_hm: float = 1.0
    det_wh: float = 0.1
    det_off: float = 1.0
    char_next: float = 1.0
    char_role: float = 0.3
    col_next: float = 1.0
    col_pair_order: float = 0.5
    seg_pair: float = 0.5


@dataclass
class TrainConfig:
    batch_size: int = 4
    grad_accum_steps: int = 4
    epochs: int = 40
    warmup_det_epochs: int = 12
    lr: float = 2.0e-4
    backbone_lr_scale: float = 0.2
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    gt_box_jitter: float = 0.08
    gt_box_drop_prob: float = 0.05
    ema_decay: float = 0.999
    use_bf16: bool = True
    use_channels_last: bool = True
    compile_mode: str = "hybrid"
    cudnn_benchmark: bool = False
    loss_weights: LossWeights = field(default_factory=LossWeights)
    output_dir: str = "checkpoints/default"
    seed: int = 42


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    data_cfg = DataConfig(**raw.get("data", {}))
    model_cfg = ModelConfig(**raw.get("model", {}))
    train_raw = dict(raw.get("train", {}))
    lw_raw = train_raw.pop("loss_weights", {})
    train_cfg = TrainConfig(loss_weights=LossWeights(**lw_raw), **train_raw)
    return ExperimentConfig(data=data_cfg, model=model_cfg, train=train_cfg)
