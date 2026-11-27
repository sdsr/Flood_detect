from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.water_edge_segmenter import parse_polygons, surface_preset_polygons  # noqa: E402
from tools.build_pseudo_yolo_dataset import mask_to_yolo_lines  # noqa: E402
from tools.label_muddy_from_seed import (  # noqa: E402
    cleanup_mask,
    estimate_hsv_thresholds,
    make_odd_kernel,
    polygons_to_mask,
    read_yolo_polygons,
    threshold_muddy,
)


FINAL_COLOR = (0, 170, 255)
YOLO_COLOR = (255, 255, 0)
COLOR_COLOR = (200, 90, 255)
SAM_COLOR = (255, 90, 60)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build reviewable YOLO segmentation auto-label candidates from "
            "YOLO masks, muddy-color road candidates, and optional SAM2 refinement."
        )
    )
    parser.add_argument("--source", required=True, help="Video path.")
    parser.add_argument("--output-dir", default="datasets/auto_label_candidates")
    parser.add_argument("--start-ms", type=float, default=0.0)
    parser.add_argument("--end-ms", type=float, default=0.0)
    parser.add_argument("--every-sec", type=float, default=5.0)
    parser.add_argument("--max-images", type=int, default=30)
    parser.add_argument("--frame-scale", type=float, default=1.0)
    parser.add_argument("--class-id", type=int, default=1)
    parser.add_argument("--skip-empty", action="store_true")

    parser.add_argument("--yolo-model", default=None, help="YOLO segmentation weight path.")
    parser.add_argument("--yolo-conf", type=float, default=0.2)
    parser.add_argument("--yolo-imgsz", type=int, default=512)
    parser.add_argument("--yolo-device", default="cpu")
    parser.add_argument(
        "--yolo-classes",
        default="1",
        help="Comma-separated class ids to keep. Use empty string for all classes.",
    )

    parser.add_argument(
        "--surface-preset",
        default="none",
        choices=(
            "none",
            "yeongildae",
            "yeongildae-road",
            "yeongildae-road-strict",
            "hakpa-harbor-road",
        ),
        help="Camera-specific valid road/surface polygons.",
    )
    parser.add_argument(
        "--surface-polygon",
        default=None,
        help="Additional normalized valid polygons, e.g. '0,0.4 1,0.2 1,1 0,1'. Use ';' for multiple.",
    )
    parser.add_argument(
        "--forbid-polygon",
        default=None,
        help="Normalized polygons to subtract, useful for sidewalk/building zones.",
    )

    parser.add_argument("--use-color", action="store_true", help="Add muddy-color candidates.")
    parser.add_argument("--seed-image", default=None, help="Optional seed image for HSV threshold estimation.")
    parser.add_argument("--seed-label", default=None, help="Optional seed YOLO label for HSV threshold estimation.")
    parser.add_argument("--h-margin", type=float, default=8.0)
    parser.add_argument("--s-margin", type=float, default=18.0)
    parser.add_argument("--v-margin", type=float, default=24.0)
    parser.add_argument("--h-min", type=float, default=8.0)
    parser.add_argument("--h-max", type=float, default=48.0)
    parser.add_argument("--s-min", type=float, default=12.0)
    parser.add_argument("--s-max", type=float, default=190.0)
    parser.add_argument("--v-min", type=float, default=45.0)
    parser.add_argument("--v-max", type=float, default=235.0)
    parser.add_argument("--color-open", type=int, default=3)
    parser.add_argument("--color-close", type=int, default=11)

    parser.add_argument("--min-area", type=int, default=900)
    parser.add_argument("--merge-close", type=int, default=7)
    parser.add_argument("--fill-holes", action="store_true")

    parser.add_argument("--sam2-refine", action="store_true")
    parser.add_argument("--sam-model", default="sam2_b.pt")
    parser.add_argument("--sam-box-expand", type=int, default=10)
    parser.add_argument("--sam-clip-expand", type=int, default=18)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    image_dir = out_dir / "images"
    label_dir = out_dir / "labels"
    overlay_dir = out_dir / "overlays"
    for directory in (image_dir, label_dir, overlay_dir):
        directory.mkdir(parents=True, exist_ok=True)
    write_data_yaml(out_dir)

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"failed to open source: {args.source}")

    valid_polygons = merge_polygons(
        surface_preset_polygons(args.surface_preset),
        parse_polygons(args.surface_polygon),
    )
    forbid_polygons = parse_polygons(args.forbid_polygon)
    thresholds = resolve_hsv_thresholds(args)

    yolo = load_yolo(args.yolo_model)
    sam = load_sam(args.sam_model) if args.sam2_refine else None
    yolo_classes = parse_class_ids(args.yolo_classes)

    metadata_path = out_dir / "meta.jsonl"
    saved = 0
    seek_ms = max(0.0, args.start_ms)
    step_ms = max(1.0, args.every_sec * 1000.0)
    with metadata_path.open("w", encoding="utf-8") as meta_file:
        while saved < args.max_images:
            if args.end_ms > 0 and seek_ms > args.end_ms:
                break
            frame, pos_ms = read_seek_frame(cap, seek_ms)
            seek_ms += step_ms
            if frame is None or pos_ms is None:
                break

            frame = resize_frame(frame, args.frame_scale)
            surface_mask = build_surface_mask(frame.shape[:2], valid_polygons, forbid_polygons)

            yolo_mask = predict_yolo_mask(
                yolo=yolo,
                frame=frame,
                conf=args.yolo_conf,
                imgsz=args.yolo_imgsz,
                device=args.yolo_device,
                classes=yolo_classes,
            )
            color_mask = (
                predict_color_mask(frame, surface_mask, thresholds, args)
                if args.use_color
                else np.zeros(frame.shape[:2], dtype=np.uint8)
            )

            candidate = cv2.bitwise_or(yolo_mask, color_mask)
            candidate = cv2.bitwise_and(candidate, surface_mask)
            candidate = postprocess_mask(candidate, args.min_area, args.merge_close, args.fill_holes)

            sam_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            if sam is not None and cv2.countNonZero(candidate) > 0:
                sam_mask = refine_with_sam2(frame, candidate, sam, args)
                sam_mask = cv2.bitwise_and(sam_mask, surface_mask)
                candidate = cv2.bitwise_or(candidate, sam_mask)
                candidate = postprocess_mask(candidate, args.min_area, args.merge_close, args.fill_holes)

            label_lines = mask_to_yolo_lines(candidate, class_id=args.class_id, min_area=args.min_area)
            if args.skip_empty and not label_lines:
                continue

            stem = f"auto_{saved:05d}_{int(pos_ms):08d}ms"
            cv2.imwrite(str(image_dir / f"{stem}.jpg"), frame)
            (label_dir / f"{stem}.txt").write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )
            overlay = draw_overlay(frame, yolo_mask, color_mask, sam_mask, candidate, stem)
            cv2.imwrite(str(overlay_dir / f"{stem}.jpg"), overlay)
            meta_file.write(
                json.dumps(
                    {
                        "name": stem,
                        "pos_ms": float(pos_ms),
                        "labels": len(label_lines),
                        "yolo_area": int(cv2.countNonZero(yolo_mask)),
                        "color_area": int(cv2.countNonZero(color_mask)),
                        "sam_area": int(cv2.countNonZero(sam_mask)),
                        "final_area": int(cv2.countNonZero(candidate)),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            meta_file.flush()

            saved += 1
            print(
                f"[{saved}/{args.max_images}] {stem} labels={len(label_lines)} "
                f"area={cv2.countNonZero(candidate)}",
                flush=True,
            )

    cap.release()
    print(f"saved {saved} frames under {out_dir.resolve()}")
    return 0


def write_data_yaml(out_dir: Path) -> None:
    (out_dir / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {out_dir.resolve().as_posix()}",
                "train: images",
                "val: images",
                "",
                "names:",
                "  0: water",
                "  1: muddy_water",
                "",
            ]
        ),
        encoding="utf-8",
    )


def merge_polygons(*items):
    merged = []
    for item in items:
        if item:
            merged.extend(item)
    return tuple(merged)


def resolve_hsv_thresholds(args) -> tuple[float, float, float, float, float, float]:
    if args.seed_image and args.seed_label:
        seed_image = cv2.imread(str(Path(args.seed_image)))
        if seed_image is None:
            raise SystemExit(f"failed to read seed image: {args.seed_image}")
        seed_polygons = read_yolo_polygons(Path(args.seed_label))
        if not seed_polygons:
            raise SystemExit(f"seed label has no polygons: {args.seed_label}")
        seed_mask = polygons_to_mask(seed_polygons, seed_image.shape[:2])
        return estimate_hsv_thresholds(seed_image, seed_mask, args)
    return (args.h_min, args.h_max, args.s_min, args.s_max, args.v_min, args.v_max)


def load_yolo(model_path: str | None):
    if not model_path:
        return None
    from ultralytics import YOLO

    path = Path(model_path)
    return YOLO(str(path if path.is_absolute() else ROOT / path))


def load_sam(model_path: str):
    from ultralytics import SAM

    path = Path(model_path)
    return SAM(str(path if path.is_absolute() else ROOT / path))


def parse_class_ids(value: str) -> list[int] | None:
    value = value.strip()
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def read_seek_frame(cap: cv2.VideoCapture, target_ms: float):
    for pos_ms in [target_ms + offset for offset in (0, 250, 500, 1000, 2000, 4000)]:
        if pos_ms > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, pos_ms)
        ok, frame = cap.read()
        if ok:
            return frame, pos_ms
    return None, None


def resize_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    scale = max(0.1, min(1.0, float(scale)))
    if scale >= 0.999:
        return frame
    width = max(1, int(round(frame.shape[1] * scale)))
    height = max(1, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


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


def predict_yolo_mask(yolo, frame, conf: float, imgsz: int, device: str, classes: list[int] | None) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if yolo is None:
        return mask
    result = yolo.predict(
        frame,
        conf=conf,
        imgsz=imgsz,
        device=device,
        classes=classes,
        verbose=False,
    )[0]
    if result.masks is None:
        return mask
    height, width = frame.shape[:2]
    for polygon in result.masks.xy:
        points = np.asarray(polygon, dtype=np.int32)
        if len(points) >= 3:
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)
            cv2.fillPoly(mask, [points], 255)
    return mask


def predict_color_mask(frame, surface_mask, thresholds, args) -> np.ndarray:
    mask = threshold_muddy(frame, surface_mask, thresholds)
    return cleanup_mask(
        mask,
        min_area=args.min_area,
        open_kernel=args.color_open,
        close_kernel=args.color_close,
    )


def postprocess_mask(mask: np.ndarray, min_area: int, close_kernel: int, fill_holes: bool) -> np.ndarray:
    out = mask.copy()
    if close_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(close_kernel))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    if fill_holes:
        out = fill_binary_holes(out)
    return cleanup_mask(out, min_area=min_area, open_kernel=0, close_kernel=0)


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def refine_with_sam2(frame, candidate_mask, sam, args) -> np.ndarray:
    boxes = component_boxes(candidate_mask, args.min_area, args.sam_box_expand)
    if not boxes:
        return np.zeros(frame.shape[:2], dtype=np.uint8)
    result = sam.predict(frame, bboxes=np.asarray(boxes, dtype=np.float32), verbose=False)[0]
    refined = np.zeros(frame.shape[:2], dtype=np.uint8)
    if result.masks is not None:
        height, width = frame.shape[:2]
        for polygon in result.masks.xy:
            points = np.asarray(polygon, dtype=np.int32)
            if len(points) >= 3:
                points[:, 0] = np.clip(points[:, 0], 0, width - 1)
                points[:, 1] = np.clip(points[:, 1], 0, height - 1)
                cv2.fillPoly(refined, [points], 255)
    if args.sam_clip_expand > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(args.sam_clip_expand))
        clip = cv2.dilate(candidate_mask, kernel)
        refined = cv2.bitwise_and(refined, clip)
    return refined


def component_boxes(mask: np.ndarray, min_area: int, expand: int) -> list[tuple[int, int, int, int]]:
    labels, stats = cv2.connectedComponentsWithStats(mask, 8)[1:3]
    height, width = mask.shape[:2]
    boxes = []
    for label_id in range(1, stats.shape[0]):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        boxes.append(
            (
                max(0, x - expand),
                max(0, y - expand),
                min(width - 1, x + w + expand),
                min(height - 1, y + h + expand),
            )
        )
    return boxes


def draw_overlay(frame, yolo_mask, color_mask, sam_mask, final_mask, stem: str) -> np.ndarray:
    out = frame.copy()
    tint(out, yolo_mask, YOLO_COLOR, 0.22)
    tint(out, color_mask, COLOR_COLOR, 0.25)
    tint(out, sam_mask, SAM_COLOR, 0.22)
    tint(out, final_mask, FINAL_COLOR, 0.32)
    draw_contours(out, final_mask, FINAL_COLOR, 3)
    draw_contours(out, yolo_mask, YOLO_COLOR, 1)
    draw_contours(out, color_mask, COLOR_COLOR, 1)
    draw_contours(out, sam_mask, SAM_COLOR, 1)
    bar = cv2.copyMakeBorder(out, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    text = (
        f"{stem} | final={cv2.countNonZero(final_mask)} "
        f"yolo={cv2.countNonZero(yolo_mask)} color={cv2.countNonZero(color_mask)} "
        f"sam={cv2.countNonZero(sam_mask)}"
    )
    cv2.putText(bar, text[:150], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def tint(image: np.ndarray, mask: np.ndarray, color, alpha: float) -> None:
    if cv2.countNonZero(mask) == 0:
        return
    overlay = image.copy()
    overlay[mask > 0] = color
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)


def draw_contours(image: np.ndarray, mask: np.ndarray, color, thickness: int) -> None:
    if cv2.countNonZero(mask) == 0:
        return
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, thickness, cv2.LINE_AA)


if __name__ == "__main__":
    raise SystemExit(main())
