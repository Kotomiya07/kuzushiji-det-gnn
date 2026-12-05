from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from kuzushiji_det_gnn.config import ExperimentConfig, load_config
from kuzushiji_det_gnn.data.dataset import IMAGENET_MEAN, IMAGENET_STD, _ceil_to_multiple
from kuzushiji_det_gnn.models.full_model import KuzushijiDetGNN


@torch.inference_mode()
def infer_image(
    model: KuzushijiDetGNN,
    image_path: str | Path,
    long_side: int = 1536,
    pad_divisor: int = 32,
    device: torch.device | None = None,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Run end-to-end character detection + reading-order sorting on a single page or spread."""
    if device is None:
        device = next(model.parameters()).device

    with Image.open(image_path) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size
        scale = long_side / float(max(orig_w, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = im_rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.uint8)

    img_t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
    img_t = (img_t - IMAGENET_MEAN) / IMAGENET_STD

    pad_h = _ceil_to_multiple(new_h, pad_divisor)
    pad_w = _ceil_to_multiple(new_w, pad_divisor)
    canvas = torch.zeros((1, 3, pad_h, pad_w), dtype=torch.float32)
    canvas[0, :, :new_h, :new_w] = img_t

    if device.type == "cuda":
        canvas = canvas.to(device, memory_format=torch.channels_last)
    else:
        canvas = canvas.to(device)
    img_sizes = torch.tensor([[float(new_w), float(new_h)]], device=device, dtype=torch.float32)

    amp_enabled = use_bf16 and device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        pred = model.predict(canvas, img_sizes)[0]

    inv_scale = 1.0 / scale
    orig_boxes = [[c * inv_scale for c in b] for b in pred["ordered_bboxes"]]
    return {
        "image_path": str(image_path),
        "orig_width": orig_w,
        "orig_height": orig_h,
        "ordered_bboxes": orig_boxes,
        "ordered_scores": pred["ordered_scores"],
        "columns": pred["columns"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end Kuzushiji detection + reading order inference")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--out", type=str, default="prediction.json")
    args = parser.parse_args()

    cfg: ExperimentConfig = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KuzushijiDetGNN(cfg.model).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    result = infer_image(
        model=model,
        image_path=args.image,
        long_side=cfg.data.long_side,
        pad_divisor=cfg.data.pad_divisor,
        device=device,
        use_bf16=cfg.train.use_bf16,
    )
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Detected {len(result['ordered_bboxes'])} chars across {len(result['columns'])} columns -> {args.out}")


if __name__ == "__main__":
    main()
