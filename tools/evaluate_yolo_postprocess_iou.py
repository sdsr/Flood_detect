from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.water_edge_segmenter import parse_polygons, surface_preset_polygons  # noqa: E402
from tools.evaluate_auto_label_methods_iou import (  # noqa: E402
    Sample,
    cleanup_mask,
    collect_samples,
    load_frames_and_masks,
    parse_floats,
    parse_ints,
    render_best,
    resolve_path,
    safe,
    split_items,
    summarize_predictions,
    yolo_result_masks_by_conf,
)
from tools.label_muddy_from_seed import make_odd_kernel, polygons_to_mask  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep YOLO-seg confidence plus ROI/morphology post-processing against manual labels."
    )
    parser.add_argument("--dataset", default="datasets/rainy_video_brush_labels_20260624")
    parser.add_argument("--image-dir", default=None)
    parser.add_argument("--label-dir", default=None)
    parser.add_argument("--outdir", default="outputs/yolo_postprocess_iou")
    parser.add_argument("--class-id", type=int, default=1, help="Manual GT class id.")
    parser.add_argument("--yolo-class-id", type=int, default=0, help="Predicted YOLO class id.")
    parser.add_argument("--max-positive", type=int, default=0)
    parser.add_argument("--max-empty", type=int, default=0)
    parser.add_argument("--empty-stride", type=int, default=5)
    parser.add_argument("--target-iou", type=float, default=0.80)

    parser.add_argument("--yolo-model", required=True)
    parser.add_argument("--yolo-confs", default="0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50")
    parser.add_argument("--yolo-imgsz", type=int, default=512)
    parser.add_argument("--yolo-device", default="cpu")

    parser.add_argument("--surface-preset", default="none")
    parser.add_argument("--surface-polygon", default=None)
    parser.add_argument("--forbid-polygon", default=None)
    parser.add_argument("--roi-modes", default="none,roi", help="Choices from none,roi.")

    parser.add_argument("--post-min-areas", default="0,600,1200,2500")
    parser.add_argument("--post-open-kernels", default="0,3")
    parser.add_argument("--post-close-kernels", default="0,5,9")
    parser.add_argument("--post-erode-kernels", default="0,3,5")
    parser.add_argument("--post-dilate-kernels", default="0,3")
    parser.add_argument("--contact-sheet-width", type=int, default=1040)
    return parser


def main() -> int:
    started = time.time()
    args = build_parser().parse_args()
    dataset = resolve_path(args.dataset)
    image_dir = resolve_path(args.image_dir) if args.image_dir else dataset / "images"
    label_dir = resolve_path(args.label_dir) if args.label_dir else dataset / "labels"
    outdir = resolve_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    samples = collect_samples(image_dir, label_dir, args.class_id, args.max_positive, args.max_empty, args.empty_stride)
    if not samples:
        raise SystemExit(f"no samples found under {image_dir}")
    frames, gt_masks = load_frames_and_masks(samples, args.class_id)
    samples = [sample for sample in samples if sample.stem in frames]
    roi_masks = build_roi_masks(args, samples, frames)

    summary = {
        "dataset": str(dataset),
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "samples": len(frames),
        "positive_samples": sum(1 for mask in gt_masks.values() if cv2.countNonZero(mask) > 0),
        "target_iou": args.target_iou,
        "yolo_model": str(resolve_path(args.yolo_model)),
        "surface_preset": args.surface_preset,
        "surface_polygon": args.surface_polygon,
        "forbid_polygon": args.forbid_polygon,
    }
    (outdir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    raw_by_conf = predict_yolo_masks(args, frames)
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_preds: dict[str, np.ndarray] | None = None
    csv_path = outdir / "results.csv"
    if csv_path.exists():
        csv_path.unlink()

    for conf, raw_preds in raw_by_conf.items():
        for roi_mode in split_items(args.roi_modes, ","):
            if roi_mode not in {"none", "roi"}:
                raise SystemExit(f"unknown roi mode: {roi_mode}")
            for min_area in parse_ints(args.post_min_areas):
                for open_kernel in parse_ints(args.post_open_kernels):
                    for close_kernel in parse_ints(args.post_close_kernels):
                        for erode_kernel in parse_ints(args.post_erode_kernels):
                            for dilate_kernel in parse_ints(args.post_dilate_kernels):
                                preds = {
                                    stem: postprocess_mask(
                                        mask,
                                        roi_masks.get(stem) if roi_mode == "roi" else None,
                                        min_area,
                                        open_kernel,
                                        close_kernel,
                                        erode_kernel,
                                        dilate_kernel,
                                    )
                                    for stem, mask in raw_preds.items()
                                }
                                method_id = (
                                    f"yolo_post:conf{conf:.3f}:roi{roi_mode}:area{min_area}:"
                                    f"open{open_kernel}:close{close_kernel}:erode{erode_kernel}:dilate{dilate_kernel}"
                                )
                                row = summarize_predictions(
                                    method_id,
                                    "yolo_postprocess",
                                    {
                                        "conf": conf,
                                        "roi_mode": roi_mode,
                                        "min_area": min_area,
                                        "open_kernel": open_kernel,
                                        "close_kernel": close_kernel,
                                        "erode_kernel": erode_kernel,
                                        "dilate_kernel": dilate_kernel,
                                        "model": Path(args.yolo_model).name,
                                    },
                                    gt_masks,
                                    preds,
                                )
                                rows.append(row)
                                append_csv(csv_path, row)
                                if best is None or sort_score(row) > sort_score(best):
                                    best = row
                                    best_preds = {stem: mask.copy() for stem, mask in preds.items()}
                                    print_metric(row, prefix="best ")

    if best is None or best_preds is None:
        raise SystemExit("no postprocess configs evaluated")
    (outdir / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    render_best(outdir, frames, gt_masks, best_preds, best, args.contact_sheet_width)
    print("best:", json.dumps(best, ensure_ascii=False, indent=2), flush=True)
    print(f"elapsed_sec={time.time() - started:.1f}", flush=True)
    if best["mean_iou_positive"] >= args.target_iou:
        print(f"target reached: {best['mean_iou_positive']:.3f} >= {args.target_iou:.3f}", flush=True)
        return 0
    print(f"target not reached. best={best['mean_iou_positive']:.3f}", flush=True)
    return 1


def predict_yolo_masks(args, frames: dict[str, np.ndarray]) -> dict[float, dict[str, np.ndarray]]:
    from ultralytics import YOLO

    confs = parse_floats(args.yolo_confs)
    min_conf = min(confs)
    model_path = resolve_path(args.yolo_model)
    if not model_path.exists():
        raise SystemExit(f"YOLO model not found: {model_path}")
    model = YOLO(str(model_path))
    by_conf: dict[float, dict[str, np.ndarray]] = {conf: {} for conf in confs}
    print(f"YOLO infer once: {model_path.name}", flush=True)
    for index, (stem, frame) in enumerate(frames.items(), start=1):
        result = model.predict(frame, conf=min_conf, imgsz=args.yolo_imgsz, device=args.yolo_device, verbose=False)[0]
        masks_by_conf = yolo_result_masks_by_conf(result, frame.shape[:2], args.yolo_class_id, confs)
        for conf, mask in masks_by_conf.items():
            by_conf[conf][stem] = mask
        if index % 20 == 0 or index == len(frames):
            print(f"  inferred {index}/{len(frames)}", flush=True)
    return by_conf


def build_roi_masks(args, samples: list[Sample], frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    valid_polygons = merge_polygons(surface_preset_polygons(args.surface_preset), parse_polygons(args.surface_polygon))
    forbid_polygons = parse_polygons(args.forbid_polygon)
    masks: dict[str, np.ndarray] = {}
    for sample in samples:
        frame = frames[sample.stem]
        height, width = frame.shape[:2]
        if valid_polygons:
            mask = polygons_to_mask(valid_polygons, (height, width))
        else:
            mask = np.full((height, width), 255, dtype=np.uint8)
        if forbid_polygons:
            forbid = polygons_to_mask(forbid_polygons, (height, width))
            mask[forbid > 0] = 0
        masks[sample.stem] = mask
    return masks


def merge_polygons(*groups):
    merged = []
    for group in groups:
        if group:
            merged.extend(group)
    return tuple(merged) or None


def postprocess_mask(
    mask: np.ndarray,
    roi: np.ndarray | None,
    min_area: int,
    open_kernel: int,
    close_kernel: int,
    erode_kernel: int,
    dilate_kernel: int,
) -> np.ndarray:
    out = np.where(mask > 0, 255, 0).astype(np.uint8)
    if roi is not None:
        out = cv2.bitwise_and(out, roi)
    if close_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(close_kernel))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    if open_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(open_kernel))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    if erode_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(erode_kernel))
        out = cv2.erode(out, kernel)
    if dilate_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(dilate_kernel))
        out = cv2.dilate(out, kernel)
    if roi is not None:
        out = cv2.bitwise_and(out, roi)
    return cleanup_mask(out, min_area=min_area, close_kernel=0, open_kernel=0)


def sort_score(row: dict[str, Any]) -> tuple[float, float, float, float, float]:
    return (
        safe(row["mean_iou_positive"]),
        safe(row["mean_dice_positive"]),
        safe(row["mean_recall_positive"]),
        safe(row["mean_precision_pred"]),
        -float(row["false_positive_empty"]),
    )


def append_csv(path: Path, row: dict[str, Any]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def print_metric(row: dict[str, Any], prefix: str = "") -> None:
    print(
        f"{prefix}{row['method_id']} | mIoU+={row['mean_iou_positive']:.3f} "
        f"rec={row['mean_recall_positive']:.3f} prec={row['mean_precision_pred']:.3f} "
        f"miss={row['misses_positive']} fp_empty={row['false_positive_empty']}",
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
