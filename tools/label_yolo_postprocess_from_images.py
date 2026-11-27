from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.bootstrap_yolo_labels_from_images import mask_to_yolo_lines  # noqa: E402
from tools.label_muddy_from_seed import make_odd_kernel  # noqa: E402
from tools.manual_label_server import IMAGE_SUFFIXES, render_label_preview  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create YOLO-seg labels using the exact YOLO polygon + postprocess path "
            "used by evaluate_yolo_postprocess_iou.py."
        )
    )
    parser.add_argument("--source-images", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--yolo-class-id", type=int, default=0)
    parser.add_argument("--write-class-id", type=int, default=1)
    parser.add_argument("--min-area", type=int, default=600)
    parser.add_argument("--open-kernel", type=int, default=0)
    parser.add_argument("--close-kernel", type=int, default=9)
    parser.add_argument("--erode-kernel", type=int, default=5)
    parser.add_argument("--dilate-kernel", type=int, default=0)
    parser.add_argument("--smooth-ratio", type=float, default=0.006)
    parser.add_argument("--curve-iterations", type=int, default=1)
    parser.add_argument("--copy-mode", choices=("copy", "hardlink"), default="copy")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.source_images.exists():
        raise SystemExit(f"source image dir not found: {args.source_images}")
    if not args.model.exists():
        raise SystemExit(f"model not found: {args.model}")
    if args.output_dir.exists() and any((args.output_dir / name).exists() for name in ("images", "labels")):
        if not args.overwrite:
            raise SystemExit(f"output dataset exists: {args.output_dir}. Use --overwrite to replace labels.")

    image_dir = args.output_dir / "images"
    label_dir = args.output_dir / "labels"
    preview_dir = args.output_dir / "previews"
    for directory in (image_dir, label_dir, preview_dir):
        directory.mkdir(parents=True, exist_ok=True)
    write_data_yaml(args.output_dir)

    images = sorted(path for path in args.source_images.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if args.max_images > 0:
        images = images[: args.max_images]
    if not images:
        raise SystemExit(f"no source images found: {args.source_images}")

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    metadata_path = args.output_dir / "auto_label_summary.csv"
    processed = 0
    labeled = 0
    polygons = 0
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image", "pred_instances", "raw_area", "post_area", "polygons"],
        )
        writer.writeheader()
        for index, src_path in enumerate(images, start=1):
            frame = cv2.imread(str(src_path))
            if frame is None:
                print(f"skip unreadable image: {src_path}", flush=True)
                continue
            raw_mask, instance_count = predict_yolo_polygon_mask(
                model=model,
                frame=frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                class_id=args.yolo_class_id,
            )
            mask = postprocess_mask(
                raw_mask,
                min_area=args.min_area,
                open_kernel=args.open_kernel,
                close_kernel=args.close_kernel,
                erode_kernel=args.erode_kernel,
                dilate_kernel=args.dilate_kernel,
            )
            lines = mask_to_yolo_lines(
                mask,
                args.write_class_id,
                args.min_area,
                args.smooth_ratio,
                args.curve_iterations,
            )

            dst_image = image_dir / src_path.name
            place_image(src_path, dst_image, args.copy_mode)
            label_path = label_dir / f"{src_path.stem}.txt"
            label_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
            render_label_preview(dst_image, label_path, preview_dir / f"{src_path.stem}_labels.jpg")

            processed += 1
            if lines:
                labeled += 1
                polygons += len(lines)
            writer.writerow(
                {
                    "image": src_path.name,
                    "pred_instances": instance_count,
                    "raw_area": int(cv2.countNonZero(raw_mask)),
                    "post_area": int(cv2.countNonZero(mask)),
                    "polygons": len(lines),
                }
            )
            if index == 1 or index % 25 == 0 or index == len(images):
                print(f"{index}/{len(images)} processed labeled={labeled} polygons={polygons}", flush=True)

    print(f"dataset: {args.output_dir.resolve()}")
    print(f"processed_images: {processed}")
    print(f"labeled_images: {labeled}")
    print(f"empty_images: {processed - labeled}")
    print(f"polygons: {polygons}")
    print(f"summary: {metadata_path.resolve()}")
    return 0


def predict_yolo_polygon_mask(model, frame, conf: float, imgsz: int, device: str, class_id: int) -> tuple[np.ndarray, int]:
    height, width = frame.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    result = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
    if result.masks is None or result.boxes is None:
        return mask, 0

    classes = result.boxes.cls.detach().cpu().numpy().astype(int).tolist()
    count = 0
    for polygon, cls in zip(result.masks.xy, classes):
        if cls != class_id:
            continue
        pts = np.asarray(polygon, dtype=np.int32)
        if len(pts) < 3:
            continue
        cv2.fillPoly(mask, [pts], 255)
        count += 1
    return mask, count


def postprocess_mask(
    mask: np.ndarray,
    min_area: int,
    open_kernel: int,
    close_kernel: int,
    erode_kernel: int,
    dilate_kernel: int,
) -> np.ndarray:
    out = np.where(mask > 0, 255, 0).astype(np.uint8)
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
    return remove_small_components(out, min_area)


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    labels, stats = cv2.connectedComponentsWithStats(np.where(mask > 0, 255, 0).astype(np.uint8), 8)[1:3]
    cleaned = np.zeros_like(mask)
    for label_id in range(1, stats.shape[0]):
        if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels == label_id] = 255
    return cleaned


def place_image(src_path: Path, dst_path: Path, copy_mode: str) -> None:
    if dst_path.exists():
        return
    if copy_mode == "hardlink":
        try:
            dst_path.hardlink_to(src_path.resolve())
            return
        except OSError:
            pass
    shutil.copy2(src_path, dst_path)


def write_data_yaml(dataset_dir: Path) -> None:
    path_text = str(dataset_dir.resolve()).replace("\\", "/")
    (dataset_dir / "data.yaml").write_text(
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
