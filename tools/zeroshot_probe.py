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


def overlay_result(image: np.ndarray, result) -> int:
    count = 0
    masks = getattr(result, "masks", None)
    if masks is not None and masks.xy is not None:
        for xy in masks.xy:
            points = np.asarray(xy, dtype=np.int32)
            if len(points) >= 3:
                overlay = image.copy()
                cv2.fillPoly(overlay, [points], PRED_COLOR)
                cv2.addWeighted(overlay, 0.4, image, 0.6, 0, image)
                cv2.polylines(image, [points], True, PRED_COLOR, 2, cv2.LINE_AA)
                count += 1
    return count


def label_bar(image: np.ndarray, text: str) -> np.ndarray:
    barred = cv2.copyMakeBorder(image, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:64], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return barred


def resize_w(image: np.ndarray, width: int) -> np.ndarray:
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-shot YOLOE probe for muddy water on representative frames.")
    parser.add_argument("--prompts", default="water,flood,puddle,brown muddy water,flooded road")
    parser.add_argument("--conf", type=float, default=0.01)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--model", default="yoloe-11s-seg.pt")
    parser.add_argument("--out", default="outputs/zeroshot/yoloe_compare.jpg")
    parser.add_argument("--panel-width", type=int, default=700)
    args = parser.parse_args()

    from ultralytics import YOLOE

    model = YOLOE(args.model)
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    model.set_classes(prompts, model.get_text_pe(prompts))

    rows = []
    for stem in FRAMES:
        image = cv2.imread(str(VAL / "images" / f"{stem}.jpg"))
        if image is None:
            print(f"skip missing frame: {stem}", file=sys.stderr)
            continue
        gt_panel = image.copy()
        gt_count = draw_gt(gt_panel, VAL / "labels" / f"{stem}.txt")
        result = model.predict(image, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        pred_panel = image.copy()
        det_count = overlay_result(pred_panel, result)

        left = label_bar(resize_w(gt_panel, args.panel_width), f"{stem[-12:]}  GT x{gt_count}")
        right = label_bar(resize_w(pred_panel, args.panel_width), f"YOLOE det x{det_count}")
        separator = np.full((left.shape[0], 4, 3), 60, dtype=np.uint8)
        rows.append(cv2.hconcat([left, separator, right]))
        print(f"{stem}: GT={gt_count}, YOLOE_det={det_count}")

    if not rows:
        raise SystemExit("no frames rendered")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.vconcat(rows))
    print(f"prompts: {prompts}")
    print(f"saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
