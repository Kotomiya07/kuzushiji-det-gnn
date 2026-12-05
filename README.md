# kuzushiji-det-gnn

End-to-end classical Japanese (Kuzushiji) **character detection + reading-order estimation** using **CenterNet-P2** and a **2-Tier Hierarchical GNN** (Vectorized k-NN GATv2 → Full-Graph SDPA Graph Transformer), designed for [`Kotomiya07/kuzushiji-dataset-coco`](https://huggingface.co/datasets/Kotomiya07/kuzushiji-dataset-coco).

## Architecture (Grounded in Full 6,151-Page EDA)

1. **Stage 1 — Shared Encoder & CenterNet-P2 (`stride=4`, `long_side=1536`)**
   - `ConvNeXt-Small` + top-down FPN returning stride-4 `P2` features so small/narrow kana (P1 width `0.56%` of long side, `h/w` up to `6.44`) remain resolvable (`~8.6×16px` at 1536px).
   - Anchor-free 1-class character center heatmap + WH/offset heads (adjacent char `IoU > 0.3` is only `0.08%`).
   - `RoIAlign(3×3)` extracts per-character visual features for GNN stages.
2. **Stage 2 — Character-Level Sparse k-NN GATv2 (`k=12`)**
   - EDA showed `k=12` covers **99.85%** of within-column transitions, while covering only **8.88%** of column-to-column jumps — motivating a 2-tier design.
   - Implemented as a **fused `[B, N, K, H, D]` tensorized GATv2** with zero scatter atomics (`torch.compile` & `bf16` friendly, no `torch-scatter` C++ dependency).
   - Predicts next-character pointer (`K` neighbors + `END_OF_COL`) and auxiliary character role (`START/MID/END/SINGLE`).
3. **Stage 3 — Column-Level Full-Graph SDPA Transformer**
   - Page column counts are small (median 10, P95 14, max 57), allowing a **full-graph Graph Transformer** via PyTorch native `F.scaled_dot_product_attention` with pairwise geometric edge bias (end-to-start vector, overlap, char size ratio).
   - Captures non-monotonic transitions (4.54% left-to-right/vertical-split, 6.30% downward column jumps) and optional `segments` grouping.

## Built-in Training & Inference Speed Optimizations

- **Upfront Pre-Resized Cache (`kuzushiji-prepare`)**: Resizes all 6,151 pages once to `1536px` + pre-computes `book_id` stratified splits and pseudo-columns (recovering all 3,294 pages without `columns` since 99.81% of `objects` are reading-ordered).
- **C++ `torchvision.io.read_image` JPEG decoding** + **Synthetic Spread Augmentation** (pairs adjacent same-book pages right-to-left for spread generalization).
- **Bucket-Padded Collation** (`N` padded to multiples of 64, `M` to 16) to minimize `torch.compile` recompilations.
- **100% Vectorized GPU CenterNet Heatmap Generation** (`scatter_reduce_(amax)`) & **Vectorized GPU k-NN** (`torch.cdist` + `topk`).
- **BF16 AMP + TF32 + `channels_last` + Fused `AdamW` + `torch.compile(mode="reduce-overhead")`**.

## Quickstart (`uv`)

```bash
uv sync
# 1. Build pre-resized 1536px cache & book-level splits
uv run kuzushiji-prepare --config configs/default.yaml

# 2. Train end-to-end
uv run kuzushiji-train --config configs/default.yaml

# 3. End-to-end inference (single page or spread)
uv run kuzushiji-infer --config configs/default.yaml --checkpoint checkpoints/default/best.pt --image page.jpg --out pred.json
```
