# kuzushiji-det-gnn

End-to-end classical Japanese (Kuzushiji) **character detection + reading-order estimation** using **CenterNet-P2** and a **2-Tier Hierarchical GNN** (Vectorized k-NN GATv2 → Full-Graph SDPA Graph Transformer + OrderNet Antisymmetric Pairwise Head), designed for [`Kotomiya07/kuzushiji-dataset-coco`](https://huggingface.co/datasets/Kotomiya07/kuzushiji-dataset-coco).

## Architecture (Grounded in Full 6,151-Page EDA)

1. **Stage 1 — Shared Encoder & CenterNet-P2 (`stride=4`, `long_side=1536`)**
   - `ConvNeXt-Small` + top-down FPN returning stride-4 `P2` features so small/narrow kana (P1 width `0.56%` of long side, `h/w` up to `6.44`) remain resolvable (`~8.6×16px` at 1536px).
   - Anchor-free 1-class character center heatmap + WH/offset heads (adjacent char `IoU > 0.3` is only `0.08%`).
   - Zero-sync dense `RoIAlign(3×3)` extracts per-character visual features without `torch.where`/`nonzero` GPU→CPU stalls.
2. **Stage 2 — Character-Level Sparse k-NN GATv2 (`k=12`)**
   - EDA showed `k=12` covers **99.85%** of within-column transitions, while covering only **8.88%** of column-to-column jumps — motivating a 2-tier design.
   - Implemented as a **fused `[B, N, K, H, D]` tensorized GATv2** with native `nn.RMSNorm` and zero scatter atomics (`torch.compile` & `bf16` friendly, no `torch-scatter` C++ dependency).
   - Predicts next-character pointer (`K` neighbors + `END_OF_COL`) and auxiliary character role (`START/MID/END/SINGLE`).
3. **Stage 3 — Column-Level Full-Graph SDPA Transformer + OrderNet Pairwise Head**
   - Page column counts are small (median 10, P95 14, max 57), allowing a **full-graph Graph Transformer** via PyTorch native `F.scaled_dot_product_attention` with pairwise geometric edge bias.
   - Jointly trains **Next-Column Pointer** (`BOS -> col_0 -> ... -> EOS`), **OrderNet-style Antisymmetric Global Pairwise Ordering** ($A_{ij} = (Q_i K_j^\top - Q_j K_i^\top)/\sqrt{D}$ for dense $O(M^2)$ supervision), and **Symmetric Same-Segment Grouping** (masked to pages with `segments`).

## Training & Inference Optimizations (Incorporating `sumi-ocr` GPU Benchmarks)

- **Hybrid Compile (`HybridCompiledDetGNN`)**: Keeps Conv2d backbone/detector in cuDNN Eager (`channels_last` NHWC) to avoid Inductor's dynamic-shape conv-backward recompilation stalls, while compiling GNN & Graph Transformer stages via `torch.compile(dynamic=True)`.
- **`cudnn.benchmark = False`**: Explicitly disabled to prevent multi-minute cuDNN algorithm search stalls on dynamic portrait/spread dimensions.
- **Zero GPU→CPU Syncs in Forward/Loss**: Pre-computes per-page median char size, `col_targets`, and `col_rank` on CPU inside `collate_pages`, and removes all `.any()` / `.item()` / `nonzero` syncs from `RoIFeatureExtractor`, `CharLevelGNN`, and `KuzushijiMultiTaskLoss`.
- **Aspect-Ratio Grouped Batching (`AspectGroupedBatchSampler`) + Bucket Padding** (`N` padded to 64, `M` to 16, image to 32) to minimize padding waste and compile guards.
- **Upfront Pre-Resized Cache (`kuzushiji-prepare`)** + C++ `torchvision.io.read_image` + Synthetic Spread Augmentation + **BF16 AMP / TF32 / Fused AdamW (`decay`/`no_decay` split) / EMA**.

## Quickstart (`uv`)

```bash
uv sync

# 1. Build pre-resized 1536px cache & book-level splits
uv run kuzushiji-prepare --config configs/default.yaml

# 2. Train end-to-end (recommended env vars from sumi-ocr RTX 4090 benchmarks)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run kuzushiji-train --config configs/default.yaml

# 3. End-to-end inference (single page or spread)
uv run kuzushiji-infer --config configs/default.yaml \
  --checkpoint checkpoints/default/best.pt \
  --image path/to/page.jpg --out pred.json
```
