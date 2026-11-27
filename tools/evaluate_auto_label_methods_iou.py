from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.label_muddy_from_seed import make_odd_kernel  # noqa: E402
from tools.tune_sam3_against_manual import (  # noqa: E402
    draw_compare_overlay,
    pixel_metrics,
    resize_width,
    stack_grid,
    yolo_label_mask,
)


@dataclass(frozen=True)
class Sample:
    image_path: Path
    label_path: Path
    stem: str
    positive: bool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate automatic muddy-water labeling methods against manual YOLO-seg labels "
            "using positive-frame mean IoU."
        )
    )
    parser.add_argument("--dataset", default="datasets/rainy_video_brush_labels_20260624")
    parser.add_argument("--image-dir", default=None)
    parser.add_argument("--label-dir", default=None)
    parser.add_argument("--outdir", default="outputs/auto_method_iou")
    parser.add_argument("--class-id", type=int, default=1)
    parser.add_argument("--target-iou", type=float, default=0.80)
    parser.add_argument("--max-positive", type=int, default=0, help="0 means all positive samples.")
    parser.add_argument("--max-empty", type=int, default=0, help="0 means all empty samples.")
    parser.add_argument("--empty-stride", type=int, default=5)
    parser.add_argument("--methods", default="yolo,rtrees,color,ensemble")

    parser.add_argument(
        "--yolo-models",
        default=(
            "models/flood_seg/yeongildae_muddy_640_std_e120_best.pt,"
            "models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt,"
            "models/flood_seg/yeongildae_manual_bg30_yolo11s_aug_e120_best.pt"
        ),
    )
    parser.add_argument("--yolo-class-id", type=int, default=1)
    parser.add_argument("--yolo-confs", default="0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50")
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-device", default="cpu")

    parser.add_argument("--feature-scale", type=float, default=0.5)
    parser.add_argument("--rtrees-train-mode", default="all", choices=("all", "holdout"))
    parser.add_argument("--rtrees-val-every-positive", type=int, default=5)
    parser.add_argument("--rtrees-pos-per-image", type=int, default=12000)
    parser.add_argument("--rtrees-neg-per-image", type=int, default=12000)
    parser.add_argument("--rtrees-max-samples", type=int, default=320000)
    parser.add_argument("--rtrees-trees", type=int, default=80)
    parser.add_argument("--rtrees-depth", type=int, default=16)
    parser.add_argument("--rtrees-min-area", default="100,300,700")
    parser.add_argument("--rtrees-close-kernels", default="0,5,9")
    parser.add_argument("--rtrees-open-kernels", default="0,3")

    parser.add_argument("--color-percentiles", default="1,3,5,10")
    parser.add_argument("--color-modes", default="hsv,lab,hsv_lab_and,hsv_lab_or")
    parser.add_argument("--color-min-areas", default="100,300,700")
    parser.add_argument("--color-close-kernels", default="0,5,9")
    parser.add_argument("--contact-sheet-width", type=int, default=1040)
    parser.add_argument("--stop-on-target", action="store_true")
    return parser


def main() -> int:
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
    positives = [sample for sample in samples if sample.positive and sample.stem in frames]
    empties = [sample for sample in samples if not sample.positive and sample.stem in frames]
    summary = {
        "dataset": str(dataset),
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "samples": len(frames),
        "positive_samples": len(positives),
        "empty_samples": len(empties),
        "target_iou": args.target_iou,
        "methods": split_items(args.methods, ","),
    }
    write_json(outdir / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    rows: list[dict[str, Any]] = []
    predictions: dict[str, dict[str, np.ndarray]] = {}
    csv_path = outdir / "results.csv"
    methods = set(split_items(args.methods, ","))

    if "yolo" in methods:
        evaluate_yolo(args, outdir, frames, gt_masks, rows, predictions, csv_path)
        maybe_stop(args, rows)

    if "color" in methods:
        evaluate_color_fit(args, frames, gt_masks, rows, predictions, csv_path)
        maybe_stop(args, rows)

    if "rtrees" in methods:
        evaluate_rtrees(args, outdir, samples, frames, gt_masks, rows, predictions, csv_path)
        maybe_stop(args, rows)

    if "ensemble" in methods:
        evaluate_ensembles(frames, gt_masks, rows, predictions, csv_path)
        maybe_stop(args, rows)

    if not rows:
        raise SystemExit("no methods evaluated")

    best = max(rows, key=sort_score)
    write_json(outdir / "best.json", best)
    render_best(outdir, frames, gt_masks, predictions[best["method_id"]], best, args.contact_sheet_width)
    print("best:", json.dumps(best, ensure_ascii=False, indent=2), flush=True)
    if best["mean_iou_positive"] >= args.target_iou:
        print(f"target reached: {best['mean_iou_positive']:.3f} >= {args.target_iou:.3f}", flush=True)
        return 0
    print(f"target not reached. best={best['mean_iou_positive']:.3f}", flush=True)
    return 1


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def split_items(value: str, sep: str) -> list[str]:
    return [part.strip() for part in str(value).split(sep) if part.strip()]


def parse_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in str(value).split(",") if part.strip()]


def parse_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in str(value).split(",") if part.strip()]


def collect_samples(
    image_dir: Path,
    label_dir: Path,
    class_id: int,
    max_positive: int,
    max_empty: int,
    empty_stride: int,
) -> list[Sample]:
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    positives: list[Sample] = []
    empties: list[Sample] = []
    for image_path in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in suffixes):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        positive = label_has_class(label_path, class_id)
        sample = Sample(image_path, label_path, image_path.stem, positive)
        if positive:
            positives.append(sample)
        else:
            empties.append(sample)
    if max_positive > 0:
        positives = positives[:max_positive]
    if empty_stride > 1:
        empties = empties[::empty_stride]
    if max_empty > 0:
        empties = empties[:max_empty]
    return positives + empties


def label_has_class(label_path: Path, class_id: int) -> bool:
    expected = str(class_id)
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 7 and parts[0] == expected:
            return True
    return False


def load_frames_and_masks(samples: list[Sample], class_id: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    frames: dict[str, np.ndarray] = {}
    gt_masks: dict[str, np.ndarray] = {}
    for sample in samples:
        frame = cv2.imread(str(sample.image_path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        frames[sample.stem] = frame
        gt_masks[sample.stem] = yolo_label_mask(sample.label_path, height, width, class_id)
    return frames, gt_masks


def evaluate_yolo(
    args,
    outdir: Path,
    frames: dict[str, np.ndarray],
    gt_masks: dict[str, np.ndarray],
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, np.ndarray]],
    csv_path: Path,
) -> None:
    from ultralytics import YOLO

    confs = parse_floats(args.yolo_confs)
    min_conf = min(confs)
    for model_text in split_items(args.yolo_models, ","):
        model_path = resolve_path(model_text)
        if not model_path.exists():
            print(f"WARNING: missing YOLO model {model_path}", file=sys.stderr, flush=True)
            continue
        model = YOLO(str(model_path))
        by_conf = {conf: {} for conf in confs}
        print(f"YOLO infer: {model_path.name}", flush=True)
        for stem, frame in frames.items():
            result = model.predict(
                frame,
                conf=min_conf,
                imgsz=args.yolo_imgsz,
                device=args.yolo_device,
                verbose=False,
            )[0]
            masks_by_conf = yolo_result_masks_by_conf(result, frame.shape[:2], args.yolo_class_id, confs)
            for conf, mask in masks_by_conf.items():
                by_conf[conf][stem] = mask
        for conf, preds in by_conf.items():
            method_id = f"yolo:{model_path.stem}:conf{conf:.3f}"
            row = summarize_predictions(method_id, "yolo", {"model": model_path.name, "conf": conf}, gt_masks, preds)
            rows.append(row)
            predictions[method_id] = preds
            append_csv(csv_path, row)
            print_metric(row)


def yolo_result_masks_by_conf(result, shape: tuple[int, int], class_id: int, confs: list[float]) -> dict[float, np.ndarray]:
    height, width = shape
    out = {conf: np.zeros((height, width), dtype=np.uint8) for conf in confs}
    if result.masks is None or result.boxes is None:
        return out
    xy = list(result.masks.xy)
    classes = result.boxes.cls.detach().cpu().numpy().astype(int).tolist()
    scores = result.boxes.conf.detach().cpu().numpy().astype(float).tolist()
    for polygon, cls, score in zip(xy, classes, scores):
        if cls != class_id:
            continue
        pts = np.asarray(polygon, dtype=np.int32)
        if len(pts) < 3:
            continue
        for conf in confs:
            if score >= conf:
                cv2.fillPoly(out[conf], [pts], 255)
    return out


def evaluate_color_fit(
    args,
    frames: dict[str, np.ndarray],
    gt_masks: dict[str, np.ndarray],
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, np.ndarray]],
    csv_path: Path,
) -> None:
    positive_pixels = collect_positive_feature_pixels(frames, gt_masks)
    if positive_pixels.size == 0:
        return
    hsv = positive_pixels[:, 3:6]
    lab = positive_pixels[:, 6:9]
    percentiles = parse_floats(args.color_percentiles)
    modes = split_items(args.color_modes, ",")
    min_areas = parse_ints(args.color_min_areas)
    close_kernels = parse_ints(args.color_close_kernels)
    for pct in percentiles:
        hsv_lo, hsv_hi = np.percentile(hsv, [pct, 100 - pct], axis=0)
        lab_lo, lab_hi = np.percentile(lab, [pct, 100 - pct], axis=0)
        for mode in modes:
            raw_preds = {}
            for stem, frame in frames.items():
                raw_preds[stem] = color_range_mask(frame, hsv_lo, hsv_hi, lab_lo, lab_hi, mode)
            for min_area in min_areas:
                for close_kernel in close_kernels:
                    preds = {
                        stem: cleanup_mask(mask, min_area=min_area, close_kernel=close_kernel, open_kernel=0)
                        for stem, mask in raw_preds.items()
                    }
                    method_id = f"color_fit:{mode}:p{pct:g}:area{min_area}:close{close_kernel}"
                    row = summarize_predictions(
                        method_id,
                        "color_fit",
                        {"mode": mode, "percentile": pct, "min_area": min_area, "close_kernel": close_kernel},
                        gt_masks,
                        preds,
                    )
                    rows.append(row)
                    predictions[method_id] = preds
                    append_csv(csv_path, row)
                    print_metric(row)


def collect_positive_feature_pixels(frames: dict[str, np.ndarray], gt_masks: dict[str, np.ndarray]) -> np.ndarray:
    chunks = []
    for stem, frame in frames.items():
        mask = gt_masks[stem] > 0
        if not np.any(mask):
            continue
        feats = feature_image(frame)
        chunks.append(feats[mask])
    return np.vstack(chunks) if chunks else np.empty((0, 11), dtype=np.float32)


def color_range_mask(
    frame: np.ndarray,
    hsv_lo: np.ndarray,
    hsv_hi: np.ndarray,
    lab_lo: np.ndarray,
    lab_hi: np.ndarray,
    mode: str,
) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] /= 179.0
    hsv[:, :, 1:] /= 255.0
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab /= 255.0
    hsv_ok = np.logical_and(hsv >= hsv_lo, hsv <= hsv_hi).all(axis=2)
    lab_ok = np.logical_and(lab >= lab_lo, lab <= lab_hi).all(axis=2)
    if mode == "hsv":
        mask = hsv_ok
    elif mode == "lab":
        mask = lab_ok
    elif mode == "hsv_lab_or":
        mask = hsv_ok | lab_ok
    else:
        mask = hsv_ok & lab_ok
    return np.where(mask, 255, 0).astype(np.uint8)


def evaluate_rtrees(
    args,
    outdir: Path,
    samples: list[Sample],
    frames: dict[str, np.ndarray],
    gt_masks: dict[str, np.ndarray],
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, np.ndarray]],
    csv_path: Path,
) -> None:
    train_stems = select_train_stems(samples, args.rtrees_train_mode, args.rtrees_val_every_positive)
    print(f"RTrees training samples: {len(train_stems)}/{len(frames)} frames", flush=True)
    model = train_rtrees(args, frames, gt_masks, train_stems)
    model_path = outdir / "rtrees_model.xml"
    model.save(str(model_path))

    raw_preds = {}
    for stem, frame in frames.items():
        raw_preds[stem] = predict_rtrees_mask(model, frame, args.feature_scale)
    for min_area in parse_ints(args.rtrees_min_area):
        for close_kernel in parse_ints(args.rtrees_close_kernels):
            for open_kernel in parse_ints(args.rtrees_open_kernels):
                preds = {
                    stem: cleanup_mask(mask, min_area=min_area, close_kernel=close_kernel, open_kernel=open_kernel)
                    for stem, mask in raw_preds.items()
                }
                method_id = f"rtrees:{args.rtrees_train_mode}:area{min_area}:open{open_kernel}:close{close_kernel}"
                row = summarize_predictions(
                    method_id,
                    "rtrees",
                    {
                        "train_mode": args.rtrees_train_mode,
                        "min_area": min_area,
                        "open_kernel": open_kernel,
                        "close_kernel": close_kernel,
                        "model": str(model_path),
                    },
                    gt_masks,
                    preds,
                )
                rows.append(row)
                predictions[method_id] = preds
                append_csv(csv_path, row)
                print_metric(row)


def select_train_stems(samples: list[Sample], mode: str, val_every_positive: int) -> set[str]:
    if mode == "all":
        return {sample.stem for sample in samples}
    train: set[str] = set()
    pos_idx = 0
    for sample in samples:
        if sample.positive:
            pos_idx += 1
            if val_every_positive > 0 and pos_idx % val_every_positive == 0:
                continue
        train.add(sample.stem)
    return train


def train_rtrees(args, frames: dict[str, np.ndarray], gt_masks: dict[str, np.ndarray], train_stems: set[str]):
    rng = np.random.default_rng(20260702)
    x_chunks = []
    y_chunks = []
    for stem in sorted(train_stems):
        frame = frames[stem]
        gt = gt_masks[stem]
        frame_s, gt_s = scale_frame_and_mask(frame, gt, args.feature_scale)
        feats = feature_image(frame_s)
        pos = np.flatnonzero(gt_s.reshape(-1) > 0)
        neg = np.flatnonzero(gt_s.reshape(-1) == 0)
        if pos.size:
            pos_take = rng.choice(pos, size=min(args.rtrees_pos_per_image, pos.size), replace=False)
            x_chunks.append(feats.reshape(-1, feats.shape[-1])[pos_take])
            y_chunks.append(np.ones(len(pos_take), dtype=np.int32))
        if neg.size:
            neg_take = rng.choice(neg, size=min(args.rtrees_neg_per_image, neg.size), replace=False)
            x_chunks.append(feats.reshape(-1, feats.shape[-1])[neg_take])
            y_chunks.append(np.zeros(len(neg_take), dtype=np.int32))
    if not x_chunks:
        raise SystemExit("no RTrees training pixels sampled")
    x = np.vstack(x_chunks).astype(np.float32)
    y = np.concatenate(y_chunks).astype(np.int32)
    if len(y) > args.rtrees_max_samples:
        idx = rng.choice(np.arange(len(y)), size=args.rtrees_max_samples, replace=False)
        x = x[idx]
        y = y[idx]
    print(f"RTrees pixels: {len(y)} pos={int(y.sum())} neg={int((y == 0).sum())}", flush=True)
    model = cv2.ml.RTrees_create()
    model.setMaxDepth(int(args.rtrees_depth))
    model.setMinSampleCount(5)
    model.setMaxCategories(2)
    model.setCalculateVarImportance(True)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, int(args.rtrees_trees), 0))
    ok = model.train(x, cv2.ml.ROW_SAMPLE, y)
    if not ok:
        raise SystemExit("RTrees training failed")
    return model


def predict_rtrees_mask(model, frame: np.ndarray, scale: float) -> np.ndarray:
    frame_s = resize_scale(frame, scale)
    feature_map = feature_image(frame_s)
    feats = feature_map.reshape(-1, feature_map.shape[-1]).astype(np.float32)
    pred = np.zeros((feats.shape[0],), dtype=np.uint8)
    chunk = 250000
    for start in range(0, feats.shape[0], chunk):
        end = min(start + chunk, feats.shape[0])
        _, resp = model.predict(feats[start:end])
        pred[start:end] = (resp.reshape(-1) > 0.5).astype(np.uint8) * 255
    mask_s = pred.reshape(frame_s.shape[:2])
    if mask_s.shape != frame.shape[:2]:
        mask_s = cv2.resize(mask_s, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask_s


def evaluate_ensembles(
    frames: dict[str, np.ndarray],
    gt_masks: dict[str, np.ndarray],
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, np.ndarray]],
    csv_path: Path,
) -> None:
    yolo_ids = [method_id for method_id in predictions if method_id.startswith("yolo:")]
    rtree_ids = [method_id for method_id in predictions if method_id.startswith("rtrees:")]
    color_ids = [method_id for method_id in predictions if method_id.startswith("color_fit:")]
    base_pairs = []
    if yolo_ids and rtree_ids:
        base_pairs.extend((best_by_id(rows, yolo_ids), best_by_id(rows, rtree_ids)))
    if yolo_ids and color_ids:
        base_pairs.extend((best_by_id(rows, yolo_ids), best_by_id(rows, color_ids)))
    unique_pairs = []
    for idx in range(0, len(base_pairs), 2):
        pair = tuple(base_pairs[idx : idx + 2])
        if len(pair) == 2 and pair not in unique_pairs:
            unique_pairs.append(pair)

    for left, right in unique_pairs:
        for op in ("union", "intersect"):
            preds = {}
            for stem in frames:
                a = predictions[left][stem] > 0
                b = predictions[right][stem] > 0
                if op == "union":
                    mask = a | b
                else:
                    mask = a & b
                preds[stem] = mask.astype(np.uint8) * 255
            method_id = f"ensemble:{op}:{left}+{right}"
            row = summarize_predictions(method_id, "ensemble", {"op": op, "left": left, "right": right}, gt_masks, preds)
            rows.append(row)
            predictions[method_id] = preds
            append_csv(csv_path, row)
            print_metric(row)


def best_by_id(rows: list[dict[str, Any]], ids: list[str]) -> str:
    candidates = [row for row in rows if row["method_id"] in ids]
    return max(candidates, key=sort_score)["method_id"]


def feature_image(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    bgr = frame.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] /= 179.0
    hsv[:, :, 1:] /= 255.0
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)[:, :, None] / 255.0
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xmap = np.tile(xs[None, :], (h, 1))[:, :, None]
    ymap = np.tile(ys[:, None], (1, w))[:, :, None]
    return np.concatenate([bgr, hsv, lab, gray, xmap, ymap], axis=2).astype(np.float32)


def resize_scale(frame: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return frame
    width = max(1, int(round(frame.shape[1] * scale)))
    height = max(1, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def scale_frame_and_mask(frame: np.ndarray, mask: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    frame_s = resize_scale(frame, scale)
    if frame_s.shape[:2] == mask.shape:
        return frame_s, mask
    mask_s = cv2.resize(mask, (frame_s.shape[1], frame_s.shape[0]), interpolation=cv2.INTER_NEAREST)
    return frame_s, mask_s


def cleanup_mask(mask: np.ndarray, min_area: int, close_kernel: int, open_kernel: int) -> np.ndarray:
    out = np.where(mask > 0, 255, 0).astype(np.uint8)
    if open_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(open_kernel))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    if close_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(close_kernel))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    labels, stats = cv2.connectedComponentsWithStats(out, 8)[1:3]
    cleaned = np.zeros_like(out)
    for label_id in range(1, stats.shape[0]):
        if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels == label_id] = 255
    return cleaned


def summarize_predictions(
    method_id: str,
    family: str,
    params: dict[str, Any],
    gt_masks: dict[str, np.ndarray],
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    metrics = [pixel_metrics(gt_masks[stem], preds[stem]) for stem in gt_masks]
    positive = [item for item in metrics if item["positive"]]
    pred_positive = [item for item in metrics if item["has_pred"]]
    return {
        "method_id": method_id,
        "family": family,
        "params": json.dumps(params, ensure_ascii=False, sort_keys=True),
        "samples": len(metrics),
        "positive_samples": len(positive),
        "mean_iou_all": nanmean([item["iou"] for item in metrics]),
        "mean_iou_positive": nanmean([item["iou"] for item in positive]),
        "mean_recall_positive": nanmean([item["recall"] for item in positive]),
        "mean_precision_pred": nanmean([item["precision"] for item in pred_positive]),
        "mean_dice_positive": nanmean([item["dice"] for item in positive]),
        "misses_positive": sum(1 for item in positive if item["pred_area"] == 0),
        "false_positive_empty": sum(1 for item in metrics if not item["positive"] and item["pred_area"] > 0),
    }


def nanmean(values: list[float]) -> float:
    arr = np.asarray([value for value in values if not math.isnan(float(value))], dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def sort_score(row: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        safe(row["mean_iou_positive"]),
        safe(row["mean_dice_positive"]),
        safe(row["mean_recall_positive"]),
        safe(row["mean_precision_pred"]),
    )


def safe(value: float) -> float:
    return -1.0 if math.isnan(float(value)) else float(value)


def append_csv(path: Path, row: dict[str, Any]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def print_metric(row: dict[str, Any]) -> None:
    print(
        f"{row['method_id']} | mIoU+={row['mean_iou_positive']:.3f} "
        f"rec={row['mean_recall_positive']:.3f} prec={row['mean_precision_pred']:.3f} "
        f"miss={row['misses_positive']} fp_empty={row['false_positive_empty']}",
        flush=True,
    )


def maybe_stop(args, rows: list[dict[str, Any]]) -> None:
    if not args.stop_on_target or not rows:
        return
    best = max(rows, key=sort_score)
    if best["mean_iou_positive"] >= args.target_iou:
        raise SystemExit(0)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def render_best(
    outdir: Path,
    frames: dict[str, np.ndarray],
    gt_masks: dict[str, np.ndarray],
    preds: dict[str, np.ndarray],
    best: dict[str, Any],
    sheet_width: int,
) -> None:
    overlay_dir = outdir / "best_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    positive_stems = [stem for stem, mask in gt_masks.items() if cv2.countNonZero(mask) > 0]
    empty_stems = [stem for stem, mask in gt_masks.items() if cv2.countNonZero(mask) == 0 and cv2.countNonZero(preds[stem]) > 0]
    show_stems = positive_stems[:12] + empty_stems[:4]
    for stem in show_stems:
        metrics = pixel_metrics(gt_masks[stem], preds[stem])
        overlay = draw_compare_overlay(frames[stem], gt_masks[stem], preds[stem], f"{stem} | IoU={metrics['iou']:.3f}")
        cv2.imwrite(str(overlay_dir / f"{stem}.jpg"), overlay)
        panels.append(resize_width(overlay, sheet_width // 2))
    if panels:
        sheet = stack_grid(panels, cols=2)
        header = np.full((58, sheet.shape[1], 3), 20, dtype=np.uint8)
        title = f"best mIoU+={best['mean_iou_positive']:.3f} method={best['method_id']}"
        cv2.putText(header, title[:170], (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.imwrite(str(outdir / "best_contact_sheet.jpg"), np.vstack([header, sheet]))


if __name__ == "__main__":
    started = time.time()
    try:
        raise SystemExit(main())
    finally:
        print(f"elapsed_sec={time.time() - started:.1f}", flush=True)
