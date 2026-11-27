from __future__ import annotations

import argparse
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
    surface_preset_polygons,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GT_COLOR = (80, 230, 80)
MUDDY_COLOR = (0, 170, 255)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render muddy-water predictions of one or more models on sample images "
            "side by side for visual QA. Optionally overlays ground-truth polygons."
        )
    )
    parser.add_argument("--images", required=True, help="Image file or folder of frames.")
    parser.add_argument(
        "--models",
        required=True,
        nargs="+",
        help="Model paths. Use 'alias=path' to set a short caption per panel.",
    )
    parser.add_argument("--labels", default=None, help="Optional YOLO-seg GT label folder.")
    parser.add_argument("--output-dir", default="outputs/visual_qa")
    parser.add_argument("--backend", default="yolo11", choices=("yolo11", "yolo26", "yolo"))
    parser.add_argument("--surface-preset", default="yeongildae-road")
    parser.add_argument("--yolo-conf", type=float, default=0.3)
    parser.add_argument("--yolo-imgsz", type=int, default=512)
    parser.add_argument("--yolo-classes", default="muddy_water")
    parser.add_argument("--min-area", type=int, default=500)
    parser.add_argument("--panel-width", type=int, default=700)
    parser.add_argument("--max-images", type=int, default=6)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    image_paths = collect_images(args.images, args.max_images)
    if not image_paths:
        raise SystemExit(f"no images found at: {args.images}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    yolo_classes = (
        tuple(part.strip() for part in args.yolo_classes.split(",") if part.strip())
        if args.yolo_classes
        else None
    )
    surface_polygons = surface_preset_polygons(args.surface_preset)

    segmenters = []
    for raw in args.models:
        alias, model_path = parse_model_arg(raw)
        path = Path(model_path)
        if not path.exists():
            print(f"WARNING: skip missing model: {path}", file=sys.stderr)
            continue
        config = EdgeConfig(
            backend=args.backend,
            muddy_color=MUDDY_COLOR,
            mask_alpha=0.35,
            edge_mode="combined",
            edge_color=MUDDY_COLOR,
            line_thickness=3,
            min_area=args.min_area,
            morph_kernel=7,
            yolo_conf=args.yolo_conf,
            yolo_imgsz=args.yolo_imgsz,
            yolo_device="cpu",
            yolo_classes=yolo_classes,
            surface_polygons=surface_polygons,
        )
        segmenters.append((alias, WaterEdgeSegmenter(config, model_path=str(path))))

    if not segmenters:
        raise SystemExit("no valid models to render")

    saved = []
    for image_path in image_paths:
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"skip unreadable image: {image_path}", file=sys.stderr)
            continue

        base = frame.copy()
        gt_count = 0
        if args.labels:
            gt_count = draw_gt_polygons(base, Path(args.labels) / f"{image_path.stem}.txt")
        panels = [(f"input + GT(green) x{gt_count}", base)]
        for alias, segmenter in segmenters:
            overlay, _, _ = segmenter.draw(frame)
            panels.append((alias, overlay))

        combined = hconcat_labeled(panels, args.panel_width)
        out_path = output_dir / f"{image_path.stem}_compare.jpg"
        cv2.imwrite(str(out_path), combined)
        saved.append(out_path)
        print(f"saved: {out_path.resolve()}")

    print(f"done: {len(saved)} comparison image(s) under {output_dir.resolve()}")
    return 0


def collect_images(images_arg: str, max_images: int) -> list[Path]:
    path = Path(images_arg)
    if path.is_file():
        return [path]
    found = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return found[: max(1, max_images)]


def parse_model_arg(raw: str) -> tuple[str, str]:
    if "=" in raw:
        alias, path = raw.split("=", 1)
        return alias.strip(), path.strip()
    return Path(raw).stem, raw


def draw_gt_polygons(image: np.ndarray, label_path: Path) -> int:
    if not label_path.exists():
        return 0
    height, width = image.shape[:2]
    polygons = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 7:
            continue
        class_id = parts[0]
        coords = [float(value) for value in parts[1:]]
        if len(coords) % 2 != 0:
            continue
        points = np.array(
            [
                [int(coords[i] * width), int(coords[i + 1] * height)]
                for i in range(0, len(coords), 2)
            ],
            dtype=np.int32,
        )
        if len(points) >= 3 and class_id in {"1"}:
            polygons.append(points)
    if polygons:
        overlay = image.copy()
        for points in polygons:
            cv2.fillPoly(overlay, [points], GT_COLOR)
        cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)
        for points in polygons:
            cv2.polylines(image, [points], True, GT_COLOR, 3, cv2.LINE_AA)
    return len(polygons)


def hconcat_labeled(panels: list[tuple[str, np.ndarray]], panel_width: int) -> np.ndarray:
    bar_height = 34
    resized = []
    for caption, image in panels:
        scale = panel_width / image.shape[1]
        height = max(1, int(round(image.shape[0] * scale)))
        panel = cv2.resize(image, (panel_width, height), interpolation=cv2.INTER_AREA)
        labeled = cv2.copyMakeBorder(panel, bar_height, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(
            labeled,
            caption[:54],
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        resized.append(labeled)

    target_height = max(panel.shape[0] for panel in resized)
    padded = [
        cv2.copyMakeBorder(panel, 0, target_height - panel.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        for panel in resized
    ]
    separator = np.full((target_height, 4, 3), 60, dtype=np.uint8)
    stacked: list[np.ndarray] = []
    for index, panel in enumerate(padded):
        stacked.append(panel)
        if index != len(padded) - 1:
            stacked.append(separator)
    return cv2.hconcat(stacked)


if __name__ == "__main__":
    raise SystemExit(main())
