from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VAL = ROOT / "datasets" / "yeongildae_manual_5s_labeled30_bg30" / "val"
FRAMES = [
    "yeongildae_00024_00121000ms",
    "yeongildae_00064_00321000ms",
    "yeongildae_00176_00881000ms",
]
GT_COLOR = (80, 230, 80)
PRED_COLOR = (0, 170, 255)


def draw_gt(image: np.ndarray, label_path: Path) -> int:
    if not label_path.exists():
        return 0
    height, width = image.shape[:2]
    polygons = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) < 7 or parts[0] not in {"1"}:
            continue
        coords = [float(value) for value in parts[1:]]
        points = np.array(
            [[int(coords[i] * width), int(coords[i + 1] * height)] for i in range(0, len(coords) - 1, 2)],
            dtype=np.int32,
        )
        if len(points) >= 3:
            polygons.append(points)
    if polygons:
        overlay = image.copy()
        for points in polygons:
            cv2.fillPoly(overlay, [points], GT_COLOR)
        cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)
        for points in polygons:
            cv2.polylines(image, [points], True, GT_COLOR, 3, cv2.LINE_AA)
    return len(polygons)


def overlay_mask(image: np.ndarray, mask: np.ndarray, color) -> None:
    binary = mask.astype(bool)
    colored = image.copy()
    colored[binary] = color
    cv2.addWeighted(colored, 0.45, image, 0.55, 0, image)
    contours, _ = cv2.findContours((binary * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA)


def label_bar(image: np.ndarray, text: str) -> np.ndarray:
    barred = cv2.copyMakeBorder(image, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:64], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return barred


def resize_w(image: np.ndarray, width: int) -> np.ndarray:
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM3 concept segmentation probe for muddy water (CPU).")
    parser.add_argument("--text", default="muddy water")
    parser.add_argument("--model", default="facebook/sam3")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--out", default="outputs/zeroshot/sam3_compare.jpg")
    parser.add_argument("--panel-width", type=int, default=700)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.model} on {device} ...", flush=True)
    t0 = time.time()
    model = Sam3Model.from_pretrained(args.model).to(device)
    model.eval()
    processor = Sam3Processor.from_pretrained(args.model)
    print(f"model loaded in {time.time() - t0:.1f}s", flush=True)

    rows = []
    for stem in FRAMES:
        image = cv2.imread(str(VAL / "images" / f"{stem}.jpg"))
        if image is None:
            print(f"skip missing frame: {stem}", file=sys.stderr)
            continue
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        inputs = processor(images=pil, text=args.text, return_tensors="pt").to(device)
        t1 = time.time()
        with torch.no_grad():
            outputs = model(**inputs)
        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=args.threshold,
            mask_threshold=args.mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]
        masks = results.get("masks", [])
        scores = results.get("scores", [])

        gt_panel = image.copy()
        gt_count = draw_gt(gt_panel, VAL / "labels" / f"{stem}.txt")
        pred_panel = image.copy()
        for mask in masks:
            overlay_mask(pred_panel, mask.cpu().numpy(), PRED_COLOR)
        top = float(max(scores)) if len(scores) else 0.0
        print(f"{stem}: GT={gt_count}, SAM3_masks={len(masks)}, top_score={top:.2f}, infer={time.time() - t1:.1f}s", flush=True)

        left = label_bar(resize_w(gt_panel, args.panel_width), f"{stem[-12:]} GT x{gt_count}")
        right = label_bar(resize_w(pred_panel, args.panel_width), f"SAM3 '{args.text}' x{len(masks)}")
        separator = np.full((left.shape[0], 4, 3), 60, dtype=np.uint8)
        rows.append(cv2.hconcat([left, separator, right]))

    if not rows:
        raise SystemExit("no frames rendered")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.vconcat(rows))
    print(f"saved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
