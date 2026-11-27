from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.water_edge_segmenter import (  # noqa: E402
    EdgeConfig,
    WaterEdgeSegmenter,
    contours_from_mask,
    surface_preset_polygons,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FILL_COLOR = (0, 174, 255)
YOLO_COLOR = (255, 255, 0)
HEURISTIC_COLOR = (190, 80, 255)
COLOR_COLOR = (80, 230, 120)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Relabel all rainy-video frame images using YOLO + color/heuristic fallback."
    )
    parser.add_argument("--source-images", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", default="yolo11", choices=("yolo", "yolo11", "yolo26"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--conf", type=float, default=0.08)
    parser.add_argument("--class-id", type=int, default=1)
    parser.add_argument("--min-area", type=int, default=450)
    parser.add_argument("--close-kernel", type=int, default=9)
    parser.add_argument("--open-kernel", type=int, default=0)
    parser.add_argument("--dilate-kernel", type=int, default=3)
    parser.add_argument("--smooth-ratio", type=float, default=0.006)
    parser.add_argument("--curve-iterations", type=int, default=1)
    parser.add_argument(
        "--fallback",
        choices=("off", "conservative", "sensitive"),
        default="sensitive",
        help="Use extra color/heuristic masks when YOLO misses weak muddy-water regions.",
    )
    parser.add_argument("--copy-mode", choices=("copy", "hardlink"), default="copy")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument(
        "--include-prefix",
        default="",
        help="Comma-separated filename prefixes to include. Empty includes all.",
    )
    parser.add_argument(
        "--exclude-prefix",
        default="",
        help="Comma-separated filename prefixes to exclude.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    include_prefixes = parse_prefixes(args.include_prefix)
    exclude_prefixes = parse_prefixes(args.exclude_prefix)
    images = [
        path
        for path in sorted(args.source_images.iterdir())
        if path.suffix.lower() in IMAGE_SUFFIXES
        and prefix_allowed(path.stem, include_prefixes, exclude_prefixes)
    ]
    if not images:
        raise SystemExit(f"no source images found: {args.source_images}")
    if not args.model.exists():
        raise SystemExit(f"model not found: {args.model}")

    image_out = args.output_dir / "images"
    label_out = args.output_dir / "labels"
    preview_out = args.output_dir / "previews"
    for directory in (image_out, label_out, preview_out):
        directory.mkdir(parents=True, exist_ok=True)
    write_data_yaml(args.output_dir)

    yolo = WaterEdgeSegmenter(
        EdgeConfig(
            backend=args.backend,
            yolo_device=args.device,
            yolo_imgsz=args.imgsz,
            yolo_conf=args.conf,
            min_area=args.min_area,
            mask_open_kernel=0,
            mask_close_kernel=args.close_kernel,
            mask_erode_kernel=0,
            mask_dilate_kernel=args.dilate_kernel,
            edge_smooth_ratio=args.smooth_ratio,
            edge_curve_iterations=args.curve_iterations,
        ),
        model_path=str(args.model),
    )

    processed = 0
    labeled = 0
    polygons = 0
    for index, src_path in enumerate(images, start=1):
        if args.max_images > 0 and processed >= args.max_images:
            break
        frame = cv2.imread(str(src_path))
        if frame is None:
            print(f"skip unreadable image: {src_path}")
            continue

        group = classify_group(src_path.stem)
        surface_mask = build_group_surface_mask(group, frame.shape[:2])

        yolo_mask = yolo.segment(frame)
        yolo_mask = cv2.bitwise_and(yolo_mask, surface_mask)

        heuristic_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        color_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        if args.fallback != "off":
            heuristic_mask = predict_group_heuristic(group, frame, surface_mask, args)
            color_mask = predict_group_color(group, frame, surface_mask, args)

        combined = cv2.bitwise_or(yolo_mask, heuristic_mask)
        combined = cv2.bitwise_or(combined, color_mask)
        combined = postprocess_mask(
            combined,
            min_area=args.min_area,
            close_kernel=args.close_kernel,
            open_kernel=args.open_kernel,
            fill_holes=args.fallback == "sensitive",
        )
        combined = cv2.bitwise_and(combined, surface_mask)

        lines = mask_to_yolo_lines(
            combined,
            class_id=args.class_id,
            min_area=args.min_area,
            smooth_ratio=args.smooth_ratio,
            curve_iterations=args.curve_iterations,
        )

        place_file(src_path, image_out / src_path.name, args.copy_mode)
        (label_out / f"{src_path.stem}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else "",
            encoding="utf-8",
        )
        preview = draw_preview(src_path.stem, frame, yolo_mask, heuristic_mask, color_mask, combined)
        cv2.imwrite(str(preview_out / f"{src_path.stem}_labels.jpg"), preview)

        processed += 1
        if lines:
            labeled += 1
            polygons += len(lines)
        if index == 1 or index % 25 == 0 or index == len(images):
            print(f"{index}/{len(images)} processed labeled={labeled} polygons={polygons}", flush=True)

    print(f"dataset: {args.output_dir.resolve()}")
    print(f"processed_images: {processed}")
    print(f"labeled_images: {labeled}")
    print(f"empty_images: {processed - labeled}")
    print(f"polygons: {polygons}")
    return 0


def classify_group(stem: str) -> str:
    if stem.startswith("hakpa_harbor"):
        return "hakpa_harbor"
    if stem.startswith("yeongildae"):
        return "yeongildae"
    if stem.startswith("ytn_flood"):
        return "ytn_flood"
    return "other"


def parse_prefixes(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def prefix_allowed(stem: str, include_prefixes: tuple[str, ...], exclude_prefixes: tuple[str, ...]) -> bool:
    if include_prefixes and not any(stem.startswith(prefix) for prefix in include_prefixes):
        return False
    if exclude_prefixes and any(stem.startswith(prefix) for prefix in exclude_prefixes):
        return False
    return True


def build_group_surface_mask(group: str, shape: tuple[int, int]) -> np.ndarray:
    if group == "hakpa_harbor":
        polygons = surface_preset_polygons("hakpa-harbor-road")
    elif group == "yeongildae":
        polygons = surface_preset_polygons("yeongildae-road-strict")
    elif group == "ytn_flood":
        polygons = None
    else:
        polygons = None
    if not polygons:
        return np.full(shape, 255, dtype=np.uint8)
    return polygons_to_mask(polygons, shape)


def predict_group_heuristic(group: str, frame: np.ndarray, surface_mask: np.ndarray, args) -> np.ndarray:
    if args.fallback == "conservative":
        return np.zeros(frame.shape[:2], dtype=np.uint8)
    config = EdgeConfig(
        backend="heuristic",
        min_area=max(200, args.min_area // 2),
        morph_kernel=max(5, args.close_kernel),
        mask_open_kernel=0,
        mask_close_kernel=max(7, args.close_kernel),
        mask_erode_kernel=0,
        mask_dilate_kernel=0,
        muddy_loose=True,
        muddy_expand_pixels=0,
        muddy_hue_min=6,
        muddy_hue_max=55 if group != "ytn_flood" else 65,
        muddy_sat_min=8 if group == "yeongildae" else 12,
        muddy_sat_max=210,
        muddy_value_min=35,
        muddy_value_max=245,
        muddy_texture_std_max=48 if group != "ytn_flood" else 62,
        surface_polygons=None,
    )
    masks = WaterEdgeSegmenter(config).segment_layers(frame)
    mask = cv2.bitwise_or(masks.muddy, masks.regular if group == "ytn_flood" else np.zeros_like(masks.muddy))
    return cv2.bitwise_and(mask, surface_mask)


def predict_group_color(group: str, frame: np.ndarray, surface_mask: np.ndarray, args) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    if args.fallback == "conservative" and group == "hakpa_harbor":
        raw = ((h >= 10) & (h <= 38) & (s >= 26) & (s <= 170) & (v >= 65) & (v <= 230))
    elif args.fallback == "conservative" and group == "yeongildae":
        raw = ((h >= 8) & (h <= 36) & (s >= 18) & (s <= 155) & (v >= 60) & (v <= 225))
    elif group == "hakpa_harbor":
        raw = ((h >= 8) & (h <= 45) & (s >= 18) & (s <= 190) & (v >= 55) & (v <= 235))
    elif group == "yeongildae":
        # Heavy rain lowers saturation, so keep this loose but clipped to the road preset.
        raw = ((h >= 5) & (h <= 42) & (s >= 8) & (s <= 175) & (v >= 50) & (v <= 235))
    elif group == "ytn_flood":
        # News footage has gray/green flood water; include low-saturation reflective water.
        brown = ((h >= 5) & (h <= 65) & (s >= 8) & (s <= 190) & (v >= 35) & (v <= 235))
        gray_reflective = ((s <= 80) & (v >= 55) & (v <= 245))
        raw = brown | gray_reflective
    else:
        raw = ((h >= 5) & (h <= 55) & (s >= 8) & (s <= 190) & (v >= 45) & (v <= 235))
    mask = np.where(raw, 255, 0).astype(np.uint8)
    mask = cv2.bitwise_and(mask, surface_mask)
    return postprocess_mask(
        mask,
        min_area=max(250, args.min_area),
        close_kernel=max(9, args.close_kernel),
        open_kernel=3 if group == "ytn_flood" else 0,
        fill_holes=False,
    )


def postprocess_mask(
    mask: np.ndarray,
    min_area: int,
    close_kernel: int,
    open_kernel: int,
    fill_holes: bool,
) -> np.ndarray:
    out = np.where(mask > 0, 255, 0).astype(np.uint8)
    if close_kernel > 1:
        out = morph(out, cv2.MORPH_CLOSE, close_kernel)
    if fill_holes:
        out = fill_binary_holes(out)
    if open_kernel > 1:
        out = morph(out, cv2.MORPH_OPEN, open_kernel)
    return filter_components(out, min_area)


def morph(mask: np.ndarray, operation: int, kernel_size: int) -> np.ndarray:
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return mask
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, operation, kernel)


def filter_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    labels, stats = cv2.connectedComponentsWithStats(mask, 8)[1:3]
    out = np.zeros_like(mask)
    for label_id in range(1, stats.shape[0]):
        if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_area:
            out[labels == label_id] = 255
    return out


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def polygons_to_mask(polygons, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    mask = np.zeros(shape, dtype=np.uint8)
    for polygon in polygons:
        points = np.asarray(
            [
                (
                    int(round(max(0.0, min(1.0, x)) * (width - 1))),
                    int(round(max(0.0, min(1.0, y)) * (height - 1))),
                )
                for x, y in polygon
            ],
            dtype=np.int32,
        )
        if len(points) >= 3:
            cv2.fillPoly(mask, [points], 255)
    return mask


def mask_to_yolo_lines(
    mask: np.ndarray,
    class_id: int,
    min_area: int,
    smooth_ratio: float,
    curve_iterations: int,
) -> list[str]:
    height, width = mask.shape[:2]
    lines: list[str] = []
    for contour in contours_from_mask(mask, min_area, smooth_ratio, curve_iterations):
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        coords = []
        for x, y in points:
            coords.append(f"{max(0.0, min(1.0, float(x) / width)):.6f}")
            coords.append(f"{max(0.0, min(1.0, float(y) / height)):.6f}")
        if len(coords) >= 6:
            lines.append(f"{class_id} " + " ".join(coords))
    return lines


def draw_preview(
    stem: str,
    frame: np.ndarray,
    yolo_mask: np.ndarray,
    heuristic_mask: np.ndarray,
    color_mask: np.ndarray,
    final_mask: np.ndarray,
) -> np.ndarray:
    out = frame.copy()
    tint(out, yolo_mask, YOLO_COLOR, 0.16)
    tint(out, heuristic_mask, HEURISTIC_COLOR, 0.14)
    tint(out, color_mask, COLOR_COLOR, 0.12)
    tint(out, final_mask, FILL_COLOR, 0.32)
    draw_contours(out, final_mask, FILL_COLOR, 3)
    bar = cv2.copyMakeBorder(out, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    text = (
        f"{stem} | final={cv2.countNonZero(final_mask)} "
        f"yolo={cv2.countNonZero(yolo_mask)} heuristic={cv2.countNonZero(heuristic_mask)} "
        f"color={cv2.countNonZero(color_mask)}"
    )
    cv2.putText(bar, text[:180], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def tint(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    if cv2.countNonZero(mask) == 0:
        return
    overlay = image.copy()
    overlay[mask > 0] = color
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)


def draw_contours(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    if cv2.countNonZero(mask) == 0:
        return
    contours = contours_from_mask(mask, min_area=1, epsilon_ratio=0.006, curve_iterations=1)
    if contours:
        cv2.polylines(image, contours, True, color, thickness, cv2.LINE_AA)


def place_file(src: Path, dst: Path, copy_mode: str) -> None:
    if dst.exists():
        dst.unlink()
    if copy_mode == "hardlink":
        try:
            dst.hardlink_to(src.resolve())
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_data_yaml(output_dir: Path) -> None:
    path_text = str(output_dir.resolve()).replace("\\", "/")
    (output_dir / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {path_text}",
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


if __name__ == "__main__":
    raise SystemExit(main())
