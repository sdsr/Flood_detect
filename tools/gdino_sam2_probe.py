from __future__ import annotations

import argparse
import sys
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
BOX_COLOR = (0, 200, 255)
SAM_COLOR = (255, 90, 60)


def draw_polys(image: np.ndarray, polygons, color, alpha: float = 0.4, thickness: int = 2) -> int:
    valid = [np.asarray(p, dtype=np.int32) for p in polygons if len(p) >= 3]
    if not valid:
        return 0
    overlay = image.copy()
    for points in valid:
        cv2.fillPoly(overlay, [points], color)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    for points in valid:
        cv2.polylines(image, [points], True, color, thickness, cv2.LINE_AA)
    return len(valid)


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
        points = [[int(coords[i] * width), int(coords[i + 1] * height)] for i in range(0, len(coords) - 1, 2)]
        polygons.append(points)
    return draw_polys(image, polygons, GT_COLOR, alpha=0.35, thickness=3)


def label_bar(image: np.ndarray, text: str) -> np.ndarray:
    barred = cv2.copyMakeBorder(image, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:64], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return barred


def resize_w(image: np.ndarray, width: int) -> np.ndarray:
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def post_process(processor, outputs, input_ids, box_thr, text_thr, size):
    fn = processor.post_process_grounded_object_detection
    try:
        return fn(outputs, input_ids, box_threshold=box_thr, text_threshold=text_thr, target_sizes=[size])
    except TypeError:
        return fn(outputs, input_ids, threshold=box_thr, text_threshold=text_thr, target_sizes=[size])


def main() -> int:
    parser = argparse.ArgumentParser(description="Grounding DINO (text->box) + SAM2 (box->mask) probe for muddy water.")
    parser.add_argument("--text", default="muddy water. flood water. puddle. flooded road.")
    parser.add_argument("--gdino", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--sam-model", default="sam2_b.pt")
    parser.add_argument("--box-thr", type=float, default=0.2)
    parser.add_argument("--text-thr", type=float, default=0.2)
    parser.add_argument("--out", default="outputs/zeroshot/gdino_sam2_compare.jpg")
    parser.add_argument("--panel-width", type=int, default=620)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from ultralytics import SAM

    processor = AutoProcessor.from_pretrained(args.gdino)
    gdino = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino)
    gdino.eval()
    sam = SAM(args.sam_model)

    rows = []
    for stem in FRAMES:
        image = cv2.imread(str(VAL / "images" / f"{stem}.jpg"))
        if image is None:
            print(f"skip missing frame: {stem}", file=sys.stderr)
            continue
        height, width = image.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        inputs = processor(images=pil, text=args.text.lower(), return_tensors="pt")
        with torch.no_grad():
            outputs = gdino(**inputs)
        result = post_process(processor, outputs, inputs.input_ids, args.box_thr, args.text_thr, (height, width))[0]
        boxes = result["boxes"].cpu().numpy() if len(result["boxes"]) else np.empty((0, 4))

        gt_panel = image.copy()
        gt_count = draw_gt(gt_panel, VAL / "labels" / f"{stem}.txt")

        box_panel = image.copy()
        for x1, y1, x2, y2 in boxes.astype(int):
            cv2.rectangle(box_panel, (x1, y1), (x2, y2), BOX_COLOR, 2)

        sam_panel = image.copy()
        sam_count = 0
        if len(boxes) > 0:
            sam_result = sam.predict(image, bboxes=boxes, verbose=False)[0]
            sam_polys = list(sam_result.masks.xy) if sam_result.masks is not None else []
            sam_count = draw_polys(sam_panel, sam_polys, SAM_COLOR)

        left = label_bar(resize_w(gt_panel, args.panel_width), f"{stem[-12:]} GT x{gt_count}")
        mid = label_bar(resize_w(box_panel, args.panel_width), f"GDINO box x{len(boxes)}")
        right = label_bar(resize_w(sam_panel, args.panel_width), f"GDINO + SAM2 x{sam_count}")
        separator = np.full((left.shape[0], 4, 3), 60, dtype=np.uint8)
        rows.append(cv2.hconcat([left, separator, mid, separator, right]))
        print(f"{stem}: GT={gt_count}, GDINO_box={len(boxes)}, SAM2={sam_count}")

    if not rows:
        raise SystemExit("no frames rendered")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.vconcat(rows))
    print(f"text prompt: {args.text}")
    print(f"saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
