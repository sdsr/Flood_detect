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

from src.water_edge_segmenter import parse_polygons, surface_preset_polygons  # noqa: E402
from tools.label_muddy_from_seed import make_odd_kernel, polygons_to_mask  # noqa: E402


GT_COLOR = (255, 220, 40)
PRED_COLOR = (0, 170, 255)
TP_COLOR = (80, 220, 80)
FP_COLOR = (60, 60, 255)
FN_COLOR = (255, 60, 60)


@dataclass(frozen=True)
class SamConfig:
    model: str
    prompt: str
    box_padding: float
    clip_to_boxes: bool
    threshold: float
    mask_threshold: float
    min_area: int
    max_area_frac: float
    close_kernel: int
    fill_holes: bool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep SAM3/SAM3.1 settings against manually drawn YOLO-seg labels "
            "and stop when mean positive-frame IoU reaches the target."
        )
    )
    parser.add_argument("--dataset", default="datasets/rainy_video_brush_labels_20260624")
    parser.add_argument("--image-dir", default=None)
    parser.add_argument("--label-dir", default=None)
    parser.add_argument("--outdir", default="outputs/sam3_manual_tuning")
    parser.add_argument("--class-id", type=int, default=1)
    parser.add_argument("--target-iou", type=float, default=0.80)
    parser.add_argument("--max-images", type=int, default=0, help="0 means all matching images.")
    parser.add_argument("--include-empty", action="store_true", help="Also evaluate images whose manual label is empty.")
    parser.add_argument("--check-only", action="store_true", help="Only validate folders/labels and SAM3 import availability.")

    parser.add_argument("--sam3-models", default="facebook/sam3")
    parser.add_argument(
        "--prompts",
        default=(
            "muddy water|brown flood water|standing muddy water on road|"
            "road covered with muddy flood water|deep flood water on road"
        ),
    )
    parser.add_argument("--thresholds", default="0.70,0.60,0.50,0.40,0.30,0.20")
    parser.add_argument("--mask-thresholds", default="0.45,0.50,0.55,0.60")
    parser.add_argument("--min-areas", default="300,700,1200")
    parser.add_argument("--max-area-fracs", default="0.18,0.28,0.40,0.55")
    parser.add_argument("--close-kernels", default="0,5,9")
    parser.add_argument("--fill-holes-options", default="false,true")
    parser.add_argument("--box-source", default="none", choices=("none", "manual", "yolo"))
    parser.add_argument("--box-padding-fracs", default="0.0,0.05,0.10")
    parser.add_argument("--negative-box-source", default="none", choices=("none", "manual-complement"))
    parser.add_argument("--negative-grid-rows", type=int, default=3)
    parser.add_argument("--negative-grid-cols", type=int, default=5)
    parser.add_argument("--negative-max-boxes", type=int, default=8)
    parser.add_argument("--negative-min-area-frac", type=float, default=0.015)
    parser.add_argument("--negative-gt-overlap-max", type=float, default=0.02)
    parser.add_argument(
        "--clip-to-boxes-options",
        default="false",
        help="Comma-separated bools. When true, intersect SAM masks with the prompt box union.",
    )
    parser.add_argument("--yolo-box-model", default="models/flood_seg/yeongildae_muddy_640_std_e120_best.pt")
    parser.add_argument("--yolo-box-conf", type=float, default=0.15)
    parser.add_argument("--yolo-box-imgsz", type=int, default=640)
    parser.add_argument("--yolo-box-device", default="cpu")
    parser.add_argument("--yolo-box-classes", default="1")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Allow Hugging Face network checks/downloads. By default cached local files are used only.",
    )
    parser.add_argument("--stop-on-target", action="store_true")
    parser.add_argument("--print-every", type=int, default=25)

    parser.add_argument(
        "--surface-preset",
        default="none",
        choices=("none", "yeongildae", "yeongildae-road", "yeongildae-road-strict", "hakpa-harbor-road"),
    )
    parser.add_argument("--surface-polygon", default=None)
    parser.add_argument("--forbid-polygon", default=None)
    parser.add_argument("--contact-sheet-width", type=int, default=1040)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset = resolve_path(args.dataset)
    image_dir = resolve_path(args.image_dir) if args.image_dir else dataset / "images"
    label_dir = resolve_path(args.label_dir) if args.label_dir else dataset / "labels"
    outdir = resolve_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    samples = collect_samples(image_dir, label_dir, args.class_id, args.include_empty, args.max_images)
    if not samples:
        raise SystemExit(f"no labeled samples found: images={image_dir} labels={label_dir}")

    gt_masks: dict[str, np.ndarray] = {}
    frames: dict[str, np.ndarray] = {}
    surface_masks: dict[str, np.ndarray] = {}
    valid_polygons = merge_polygons(surface_preset_polygons(args.surface_preset), parse_polygons(args.surface_polygon))
    forbid_polygons = parse_polygons(args.forbid_polygon)
    for image_path, label_path in samples:
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        gt_mask = yolo_label_mask(label_path, height, width, args.class_id)
        frames[image_path.stem] = frame
        gt_masks[image_path.stem] = gt_mask
        surface_masks[image_path.stem] = build_surface_mask((height, width), valid_polygons, forbid_polygons)

    if not frames:
        raise SystemExit("no readable frames found")

    availability = sam3_availability()
    summary = {
        "dataset": str(dataset),
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "samples": len(frames),
        "positive_samples": sum(1 for mask in gt_masks.values() if cv2.countNonZero(mask) > 0),
        "target_iou": args.target_iou,
        "sam3_available": availability["available"],
        "sam3_error": availability["error"],
    }
    (outdir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if args.check_only:
        return 0 if availability["available"] else 2
    if not availability["available"]:
        raise SystemExit(
            "SAM3 is not available in this .venv. Install a transformers build that exposes "
            "Sam3Model/Sam3Processor, then rerun this script."
        )

    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    device = choose_device(args.device, torch)
    models = split_items(args.sam3_models, ",")
    prompts = split_items(args.prompts, "|")
    thresholds = parse_float_list(args.thresholds)
    mask_thresholds = parse_float_list(args.mask_thresholds)
    min_areas = parse_int_list(args.min_areas)
    max_area_fracs = parse_float_list(args.max_area_fracs)
    close_kernels = parse_int_list(args.close_kernels)
    fill_options = parse_bool_list(args.fill_holes_options)
    box_paddings = parse_float_list(args.box_padding_fracs) if args.box_source != "none" else [0.0]
    clip_options = parse_bool_list(args.clip_to_boxes_options) if args.box_source != "none" else [False]
    box_maps = build_box_maps(args, samples, frames, gt_masks, box_paddings)
    box_label_maps = build_box_label_maps(args, box_maps, frames, gt_masks, surface_masks)
    configs = [
        SamConfig(
            model,
            prompt,
            box_padding,
            clip_to_boxes,
            threshold,
            mask_threshold,
            min_area,
            max_area_frac,
            close_kernel,
            fill_holes,
        )
        for model in models
        for prompt in prompts
        for box_padding in box_paddings
        for clip_to_boxes in clip_options
        for threshold in thresholds
        for mask_threshold in mask_thresholds
        for min_area in min_areas
        for max_area_frac in max_area_fracs
        for close_kernel in close_kernels
        for fill_holes in fill_options
    ]

    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    predictions_by_best: dict[str, np.ndarray] = {}
    csv_path = outdir / "results.csv"
    cache: dict[tuple[str, str, float], dict[str, Any]] = {}

    for model_name in models:
        print(f"loading {model_name} on {device} ...", flush=True)
        t0 = time.time()
        load_kwargs = {"local_files_only": not args.allow_downloads}
        model = Sam3Model.from_pretrained(model_name, **load_kwargs).to(device)
        model.eval()
        processor = Sam3Processor.from_pretrained(model_name, use_fast=False, **load_kwargs)
        print(f"loaded {model_name} in {time.time() - t0:.1f}s", flush=True)

        infer_keys = sorted(
            {
                (stem, config.prompt, config.box_padding)
                for config in configs
                if config.model == model_name
                for stem in frames
            }
        )
        for stem, prompt, box_padding in infer_keys:
            frame = frames[stem]
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            boxes = box_maps.get(box_padding, {}).get(stem, [])
            box_labels = box_label_maps.get(box_padding, {}).get(stem, [])
            prompt_text = resolve_prompt_text(prompt, boxes)
            if args.box_source != "none" and not boxes and prompt_text is None:
                cache[(stem, prompt, box_padding)] = {"inputs": None, "outputs": None}
                continue
            inputs = processor(
                images=pil,
                text=prompt_text,
                input_boxes=[boxes] if boxes else None,
                input_boxes_labels=[box_labels] if boxes and box_labels else None,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            cache[(stem, prompt, box_padding)] = {"inputs": inputs, "outputs": outputs}
            if boxes:
                positives = sum(1 for label in box_labels if label == 1)
                negatives = sum(1 for label in box_labels if label == 0)
                box_note = f" boxes={positives}+{negatives} pad={box_padding:.2f}"
            else:
                box_note = ""
            print(f"inferred {stem} | {prompt}{box_note}", flush=True)

        model_configs = [config for config in configs if config.model == model_name]
        for idx, config in enumerate(model_configs, start=1):
            per_image: dict[str, np.ndarray] = {}
            metrics = []
            for stem, frame in frames.items():
                height, width = frame.shape[:2]
                item = cache[(stem, config.prompt, config.box_padding)]
                box_mask = None
                if config.clip_to_boxes:
                    boxes = box_maps.get(config.box_padding, {}).get(stem, [])
                    labels = box_label_maps.get(config.box_padding, {}).get(stem, [])
                    positive_boxes = [box for box, label in zip(boxes, labels) if label == 1]
                    box_mask = boxes_to_mask(positive_boxes, height, width)
                pred = sam_output_to_mask(
                    processor=processor,
                    outputs=item["outputs"],
                    inputs=item["inputs"],
                    shape=(height, width),
                    threshold=config.threshold,
                    mask_threshold=config.mask_threshold,
                    surface_mask=surface_masks[stem],
                    allowed_mask=box_mask,
                    min_area=config.min_area,
                    max_area_frac=config.max_area_frac,
                    close_kernel=config.close_kernel,
                    fill_holes=config.fill_holes,
                )
                per_image[stem] = pred
                metrics.append(pixel_metrics(gt_masks[stem], pred))

            row = summarize_config(config, metrics)
            rows.append(row)
            append_csv(csv_path, row)
            current_score = row["mean_iou_positive"]
            improved = best is None or sort_score(row) > sort_score(best)
            if improved:
                best = row
                predictions_by_best = per_image
                write_best(outdir, best)
                render_best_overlays(outdir, frames, gt_masks, predictions_by_best, row, args.contact_sheet_width)

            if improved or idx == 1 or idx == len(model_configs) or idx % max(1, args.print_every) == 0:
                marker = "best" if improved else "scan"
                print(
                    f"[{marker} {idx}/{len(model_configs)}] mIoU_pos={current_score:.3f} "
                    f"rec={row['mean_recall_positive']:.3f} prec={row['mean_precision_pred']:.3f} "
                    f"prompt={config.prompt!r} th={config.threshold:.2f} mth={config.mask_threshold:.2f} "
                    f"area_frac={config.max_area_frac:.2f} box_pad={config.box_padding:.2f} "
                    f"clip_box={int(config.clip_to_boxes)}",
                    flush=True,
                )
            if args.stop_on_target and current_score >= args.target_iou:
                print(f"target reached: mean_iou_positive={current_score:.3f}", flush=True)
                return 0

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    if best:
        print("best:", json.dumps(best, ensure_ascii=False, indent=2), flush=True)
        if best["mean_iou_positive"] >= args.target_iou:
            print(f"target reached: {best['mean_iou_positive']:.3f} >= {args.target_iou:.3f}", flush=True)
            return 0
    print(f"target not reached. best={best['mean_iou_positive'] if best else float('nan'):.3f}", flush=True)
    return 1


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def collect_samples(image_dir: Path, label_dir: Path, class_id: int, include_empty: bool, max_images: int):
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [path for path in sorted(image_dir.iterdir()) if path.suffix.lower() in suffixes]
    samples = []
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        if include_empty or label_has_class(label_path, class_id):
            samples.append((image_path, label_path))
        if max_images > 0 and len(samples) >= max_images:
            break
    return samples


def label_has_class(label_path: Path, class_id: int) -> bool:
    expected = str(class_id)
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 7 and parts[0] == expected:
            return True
    return False


def yolo_label_mask(label_path: Path, height: int, width: int, class_id: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    expected = str(class_id)
    if not label_path.exists():
        return mask
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 7 or parts[0] != expected:
            continue
        coords = [float(value) for value in parts[1:]]
        points = []
        for idx in range(0, len(coords) - 1, 2):
            x = int(round(max(0.0, min(1.0, coords[idx])) * (width - 1)))
            y = int(round(max(0.0, min(1.0, coords[idx + 1])) * (height - 1)))
            points.append((x, y))
        if len(points) >= 3:
            cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 255)
    return mask


def build_surface_mask(shape: tuple[int, int], valid_polygons, forbid_polygons) -> np.ndarray:
    height, width = shape
    if valid_polygons:
        mask = polygons_to_mask(valid_polygons, shape)
    else:
        mask = np.full((height, width), 255, dtype=np.uint8)
    if forbid_polygons:
        forbid = polygons_to_mask(forbid_polygons, shape)
        mask[forbid > 0] = 0
    return mask


def build_box_maps(
    args,
    samples: list[tuple[Path, Path]],
    frames: dict[str, np.ndarray],
    gt_masks: dict[str, np.ndarray],
    paddings: list[float],
) -> dict[float, dict[str, list[list[float]]]]:
    if args.box_source == "none":
        return {0.0: {stem: [] for stem in frames}}
    if args.box_source == "manual":
        label_by_stem = {image_path.stem: label_path for image_path, label_path in samples}
        result: dict[float, dict[str, list[list[float]]]] = {}
        for padding in paddings:
            per_frame = {}
            for stem, frame in frames.items():
                height, width = frame.shape[:2]
                per_frame[stem] = boxes_from_yolo_label(
                    label_by_stem[stem],
                    height,
                    width,
                    args.class_id,
                    padding,
                )
            result[padding] = per_frame
        return result
    if args.box_source == "yolo":
        return build_yolo_box_maps(args, frames, paddings)
    raise ValueError(f"unsupported box source: {args.box_source}")


def build_box_label_maps(
    args,
    box_maps: dict[float, dict[str, list[list[float]]]],
    frames: dict[str, np.ndarray],
    gt_masks: dict[str, np.ndarray],
    surface_masks: dict[str, np.ndarray],
) -> dict[float, dict[str, list[int]]]:
    result: dict[float, dict[str, list[int]]] = {}
    for padding, per_frame in box_maps.items():
        result[padding] = {}
        for stem, boxes in per_frame.items():
            labels = [1] * len(boxes)
            if args.negative_box_source == "manual-complement" and boxes:
                height, width = frames[stem].shape[:2]
                negatives = negative_boxes_from_manual_complement(
                    gt_masks[stem],
                    surface_masks[stem],
                    height,
                    width,
                    args.negative_grid_rows,
                    args.negative_grid_cols,
                    args.negative_max_boxes,
                    args.negative_min_area_frac,
                    args.negative_gt_overlap_max,
                )
                boxes.extend(negatives)
                labels.extend([0] * len(negatives))
            result[padding][stem] = labels
    return result


def negative_boxes_from_manual_complement(
    gt_mask: np.ndarray,
    surface_mask: np.ndarray,
    height: int,
    width: int,
    rows: int,
    cols: int,
    max_boxes: int,
    min_area_frac: float,
    gt_overlap_max: float,
) -> list[list[float]]:
    if max_boxes <= 0:
        return []
    rows = max(1, rows)
    cols = max(1, cols)
    min_area = max(1, int(height * width * min_area_frac))
    safe_gt = gt_mask
    if cv2.countNonZero(safe_gt) > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(21))
        safe_gt = cv2.dilate(safe_gt, kernel)

    candidates: list[tuple[int, list[float]]] = []
    for row in range(rows):
        y1 = int(round(row * height / rows))
        y2 = int(round((row + 1) * height / rows)) - 1
        for col in range(cols):
            x1 = int(round(col * width / cols))
            x2 = int(round((col + 1) * width / cols)) - 1
            if x2 <= x1 or y2 <= y1:
                continue
            cell_surface = surface_mask[y1 : y2 + 1, x1 : x2 + 1] > 0
            valid_area = int(cell_surface.sum())
            if valid_area < min_area:
                continue
            cell_gt = safe_gt[y1 : y2 + 1, x1 : x2 + 1] > 0
            gt_overlap = int(np.logical_and(cell_surface, cell_gt).sum()) / max(1, valid_area)
            if gt_overlap <= gt_overlap_max:
                candidates.append((valid_area, [float(x1), float(y1), float(x2), float(y2)]))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in candidates[:max_boxes]]


def boxes_from_yolo_label(label_path: Path, height: int, width: int, class_id: int, padding: float) -> list[list[float]]:
    boxes = []
    expected = str(class_id)
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 7 or parts[0] != expected:
            continue
        coords = [float(value) for value in parts[1:]]
        xs = [max(0.0, min(1.0, coords[idx])) * (width - 1) for idx in range(0, len(coords) - 1, 2)]
        ys = [max(0.0, min(1.0, coords[idx + 1])) * (height - 1) for idx in range(0, len(coords) - 1, 2)]
        if len(xs) >= 3 and len(ys) >= 3:
            boxes.append(expand_box([min(xs), min(ys), max(xs), max(ys)], width, height, padding))
    return boxes


def boxes_to_mask(boxes: list[list[float]], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = clip_box(box, width, height)
        cv2.rectangle(
            mask,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            255,
            thickness=-1,
        )
    return mask


def build_yolo_box_maps(args, frames: dict[str, np.ndarray], paddings: list[float]) -> dict[float, dict[str, list[list[float]]]]:
    from ultralytics import YOLO

    model_path = resolve_path(args.yolo_box_model)
    model = YOLO(str(model_path))
    classes = parse_class_ids(args.yolo_box_classes)
    raw_boxes: dict[str, list[list[float]]] = {}
    for stem, frame in frames.items():
        result = model.predict(
            frame,
            conf=args.yolo_box_conf,
            imgsz=args.yolo_box_imgsz,
            device=args.yolo_box_device,
            classes=classes,
            verbose=False,
        )[0]
        height, width = frame.shape[:2]
        boxes: list[list[float]] = []
        if result.masks is not None:
            for polygon in result.masks.xy:
                points = np.asarray(polygon, dtype=np.float32)
                if len(points) >= 3:
                    x1, y1 = points.min(axis=0)
                    x2, y2 = points.max(axis=0)
                    boxes.append([float(x1), float(y1), float(x2), float(y2)])
        elif result.boxes is not None:
            for box in result.boxes.xyxy.detach().cpu().numpy().tolist():
                boxes.append([float(value) for value in box[:4]])
        raw_boxes[stem] = [clip_box(box, width, height) for box in boxes]

    box_maps: dict[float, dict[str, list[list[float]]]] = {}
    for padding in paddings:
        box_maps[padding] = {
            stem: [expand_box(box, frames[stem].shape[1], frames[stem].shape[0], padding) for box in boxes]
            for stem, boxes in raw_boxes.items()
        }
    return box_maps


def parse_class_ids(value: str) -> list[int] | None:
    value = value.strip()
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def expand_box(box: list[float], width: int, height: int, padding: float) -> list[float]:
    x1, y1, x2, y2 = box
    pad_x = max(2.0, (x2 - x1) * float(padding))
    pad_y = max(2.0, (y2 - y1) * float(padding))
    return clip_box([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y], width, height)


def clip_box(box: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(width - 1), float(x1)))
    y1 = max(0.0, min(float(height - 1), float(y1)))
    x2 = max(0.0, min(float(width - 1), float(x2)))
    y2 = max(0.0, min(float(height - 1), float(y2)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def resolve_prompt_text(prompt: str, boxes: list[list[float]]) -> str | None:
    token = prompt.strip().lower()
    if boxes and token in {"__visual__", "visual", "box", "boxes"}:
        return None
    return prompt


def merge_polygons(*items):
    merged = []
    for item in items:
        if item:
            merged.extend(item)
    return tuple(merged)


def sam3_availability() -> dict[str, Any]:
    try:
        import transformers

        if not hasattr(transformers, "Sam3Model") or not hasattr(transformers, "Sam3Processor"):
            return {
                "available": False,
                "error": f"transformers {transformers.__version__} has no Sam3Model/Sam3Processor",
            }
        return {"available": True, "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": repr(exc)}


def choose_device(value: str, torch_module) -> str:
    value = value.lower().strip()
    if value == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if value == "cuda" and not torch_module.cuda.is_available():
        return "cpu"
    return value


def split_items(value: str, sep: str) -> list[str]:
    return [part.strip() for part in value.split(sep) if part.strip()]


def parse_float_list(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_bool_list(value: str) -> list[bool]:
    result = []
    for part in value.split(","):
        token = part.strip().lower()
        if not token:
            continue
        result.append(token in {"1", "true", "yes", "y"})
    return result or [False]


def sam_output_to_mask(
    processor,
    outputs,
    inputs,
    shape: tuple[int, int],
    threshold: float,
    mask_threshold: float,
    surface_mask: np.ndarray,
    allowed_mask: np.ndarray | None,
    min_area: int,
    max_area_frac: float,
    close_kernel: int,
    fill_holes: bool,
) -> np.ndarray:
    height, width = shape
    if outputs is None or inputs is None:
        return np.zeros((height, width), dtype=np.uint8)
    target_sizes = inputs.get("original_sizes").tolist()
    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=target_sizes,
    )[0]
    masks = results.get("masks", [])
    union = np.zeros((height, width), dtype=np.uint8)
    valid_mask = surface_mask
    if allowed_mask is not None:
        valid_mask = cv2.bitwise_and(surface_mask, allowed_mask)
    surface_area = max(1, int(cv2.countNonZero(surface_mask)))
    for mask_tensor in masks:
        mask = np.asarray(mask_tensor.detach().cpu().numpy()).astype(bool)
        if mask.shape != (height, width):
            mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
        mask_u8 = mask.astype(np.uint8) * 255
        clipped = cv2.bitwise_and(mask_u8, valid_mask)
        area = int(cv2.countNonZero(clipped))
        if area < min_area:
            continue
        if area / surface_area > max_area_frac:
            continue
        union = cv2.bitwise_or(union, clipped)
    result = postprocess(union, min_area, close_kernel, fill_holes)
    if allowed_mask is not None:
        result = cv2.bitwise_and(result, valid_mask)
    return result


def postprocess(mask: np.ndarray, min_area: int, close_kernel: int, fill_holes: bool) -> np.ndarray:
    out = mask.copy()
    if close_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(close_kernel))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    if fill_holes:
        out = fill_binary_holes(out)
    labels, stats = cv2.connectedComponentsWithStats(out, 8)[1:3]
    cleaned = np.zeros_like(out)
    for label_id in range(1, stats.shape[0]):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= min_area:
            cleaned[labels == label_id] = 255
    return cleaned


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    if cv2.countNonZero(mask) == 0:
        return mask
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def pixel_metrics(gt: np.ndarray, pred: np.ndarray) -> dict[str, float | int | bool]:
    gt_b = gt > 0
    pred_b = pred > 0
    inter = int(np.logical_and(gt_b, pred_b).sum())
    gt_area = int(gt_b.sum())
    pred_area = int(pred_b.sum())
    union = gt_area + pred_area - inter
    iou = inter / union if union else 1.0
    recall = inter / gt_area if gt_area else math.nan
    precision = inter / pred_area if pred_area else math.nan
    dice = (2 * inter / (gt_area + pred_area)) if (gt_area + pred_area) else 1.0
    return {
        "iou": iou,
        "recall": recall,
        "precision": precision,
        "dice": dice,
        "gt_area": gt_area,
        "pred_area": pred_area,
        "positive": gt_area > 0,
        "has_pred": pred_area > 0,
    }


def summarize_config(config: SamConfig, metrics: list[dict[str, Any]]) -> dict[str, Any]:
    positive = [item for item in metrics if item["positive"]]
    pred_positive = [item for item in metrics if item["has_pred"]]
    return {
        "model": config.model,
        "prompt": config.prompt,
        "box_padding": config.box_padding,
        "clip_to_boxes": config.clip_to_boxes,
        "threshold": config.threshold,
        "mask_threshold": config.mask_threshold,
        "min_area": config.min_area,
        "max_area_frac": config.max_area_frac,
        "close_kernel": config.close_kernel,
        "fill_holes": config.fill_holes,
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


def sort_score(row: dict[str, Any]) -> tuple[float, float, float]:
    return (
        safe_score(row["mean_iou_positive"]),
        safe_score(row["mean_recall_positive"]),
        safe_score(row["mean_precision_pred"]),
    )


def safe_score(value: float) -> float:
    return -1.0 if math.isnan(float(value)) else float(value)


def append_csv(path: Path, row: dict[str, Any]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_best(outdir: Path, best: dict[str, Any]) -> None:
    (outdir / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")


def render_best_overlays(
    outdir: Path,
    frames: dict[str, np.ndarray],
    gt_masks: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    best: dict[str, Any],
    sheet_width: int,
) -> None:
    overlay_dir = outdir / "best_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    for stem in sorted(frames):
        frame = frames[stem]
        gt = gt_masks[stem]
        pred = predictions[stem]
        metrics = pixel_metrics(gt, pred)
        overlay = draw_compare_overlay(frame, gt, pred, f"{stem} | IoU={metrics['iou']:.3f}")
        path = overlay_dir / f"{stem}.jpg"
        cv2.imwrite(str(path), overlay)
        panels.append(resize_width(overlay, sheet_width // 2))
    if panels:
        sheet = stack_grid(panels, cols=2)
        header = np.full((54, sheet.shape[1], 3), 20, dtype=np.uint8)
        title = (
            f"best mIoU+={best['mean_iou_positive']:.3f} "
            f"prompt={best['prompt']} th={best['threshold']} mask={best['mask_threshold']}"
        )
        cv2.putText(header, title[:180], (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.imwrite(str(outdir / "best_contact_sheet.jpg"), np.vstack([header, sheet]))


def draw_compare_overlay(frame: np.ndarray, gt: np.ndarray, pred: np.ndarray, title: str) -> np.ndarray:
    out = frame.copy()
    gt_b = gt > 0
    pred_b = pred > 0
    tp = np.logical_and(gt_b, pred_b)
    fp = np.logical_and(~gt_b, pred_b)
    fn = np.logical_and(gt_b, ~pred_b)
    tint(out, tp, TP_COLOR, 0.42)
    tint(out, fp, FP_COLOR, 0.42)
    tint(out, fn, FN_COLOR, 0.42)
    draw_contours(out, gt, GT_COLOR, 2)
    draw_contours(out, pred, PRED_COLOR, 2)
    bar = cv2.copyMakeBorder(out, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(bar, title[:150], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def tint(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    if not np.any(mask):
        return
    overlay = image.copy()
    overlay[mask] = color
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)


def draw_contours(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    if cv2.countNonZero(mask) == 0:
        return
    contours, _ = cv2.findContours(np.where(mask > 0, 255, 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, thickness, cv2.LINE_AA)


def resize_width(image: np.ndarray, width: int) -> np.ndarray:
    scale = width / image.shape[1]
    height = max(1, int(round(image.shape[0] * scale)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def stack_grid(images: list[np.ndarray], cols: int) -> np.ndarray:
    if not images:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    cols = max(1, cols)
    width = max(image.shape[1] for image in images)
    height = max(image.shape[0] for image in images)
    padded = []
    for image in images:
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[: image.shape[0], : image.shape[1]] = image
        padded.append(canvas)
    rows = []
    for idx in range(0, len(padded), cols):
        row = padded[idx : idx + cols]
        while len(row) < cols:
            row.append(np.zeros((height, width, 3), dtype=np.uint8))
        rows.append(np.hstack(row))
    return np.vstack(rows)


if __name__ == "__main__":
    raise SystemExit(main())
