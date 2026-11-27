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

from src.water_edge_segmenter import contours_from_mask


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CLASS_COLORS = {
    0: (232, 217, 22),
    1: (0, 174, 255),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smooth existing flat YOLO-seg polygon labels and write a new dataset."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--image-subdir", default="images")
    parser.add_argument("--label-subdir", default="labels")
    parser.add_argument("--preview-dir", default="previews")
    parser.add_argument("--min-area", type=int, default=300)
    parser.add_argument("--smooth-ratio", type=float, default=0.003)
    parser.add_argument("--curve-iterations", type=int, default=1)
    parser.add_argument("--close-kernel", type=int, default=5)
    parser.add_argument("--open-kernel", type=int, default=0)
    parser.add_argument("--fill-holes", action="store_true")
    parser.add_argument("--copy-mode", choices=("copy", "hardlink"), default="copy")
    parser.add_argument("--no-previews", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_dir = args.dataset / args.image_subdir
    label_dir = args.dataset / args.label_subdir
    if not image_dir.exists():
        raise SystemExit(f"image dir not found: {image_dir}")
    if not label_dir.exists():
        raise SystemExit(f"label dir not found: {label_dir}")

    out_image_dir = args.output_dir / "images"
    out_label_dir = args.output_dir / "labels"
    out_preview_dir = args.output_dir / args.preview_dir
    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_previews:
        out_preview_dir.mkdir(parents=True, exist_ok=True)
    write_data_yaml(args.output_dir)

    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    written = 0
    nonempty = 0
    polygons = 0
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"skip unreadable image: {image_path}")
            continue

        place_file(image_path, out_image_dir / image_path.name, args.copy_mode)
        masks = read_label_masks(label_dir / f"{image_path.stem}.txt", image.shape[:2])
        lines: list[str] = []
        smoothed_masks: dict[int, np.ndarray] = {}
        for class_id, mask in sorted(masks.items()):
            smoothed = smooth_mask(
                mask,
                close_kernel=args.close_kernel,
                open_kernel=args.open_kernel,
                fill_holes=args.fill_holes,
            )
            smoothed_masks[class_id] = smoothed
            class_lines = mask_to_lines(
                smoothed,
                class_id=class_id,
                min_area=args.min_area,
                smooth_ratio=args.smooth_ratio,
                curve_iterations=args.curve_iterations,
            )
            lines.extend(class_lines)

        (out_label_dir / f"{image_path.stem}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else "",
            encoding="utf-8",
        )
        if lines:
            nonempty += 1
            polygons += len(lines)
        written += 1

        if not args.no_previews:
            preview = draw_preview(image, smoothed_masks, args.min_area, args.smooth_ratio, args.curve_iterations)
            cv2.imwrite(str(out_preview_dir / f"{image_path.stem}_labels.jpg"), preview)

    print(f"source={args.dataset}")
    print(f"output={args.output_dir.resolve()}")
    print(f"images={written}")
    print(f"labeled_images={nonempty}")
    print(f"polygons={polygons}")
    return 0


def read_label_masks(label_path: Path, shape: tuple[int, int]) -> dict[int, np.ndarray]:
    height, width = shape
    masks: dict[int, np.ndarray] = {}
    if not label_path.exists():
        return masks
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        class_id = int(float(parts[0]))
        coords = [float(value) for value in parts[1:]]
        points = []
        for x, y in zip(coords[0::2], coords[1::2]):
            px = int(round(max(0.0, min(1.0, x)) * (width - 1)))
            py = int(round(max(0.0, min(1.0, y)) * (height - 1)))
            points.append((px, py))
        if len(points) < 3:
            continue
        mask = masks.setdefault(class_id, np.zeros(shape, dtype=np.uint8))
        cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 255)
    return masks


def smooth_mask(mask: np.ndarray, close_kernel: int, open_kernel: int, fill_holes: bool) -> np.ndarray:
    result = np.where(mask > 0, 255, 0).astype(np.uint8)
    if fill_holes:
        result = fill_binary_holes(result)
    if close_kernel > 1:
        result = morph(result, cv2.MORPH_CLOSE, close_kernel)
    if open_kernel > 1:
        result = morph(result, cv2.MORPH_OPEN, open_kernel)
    return result


def morph(mask: np.ndarray, operation: int, kernel_size: int) -> np.ndarray:
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return mask
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, operation, kernel)


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def mask_to_lines(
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
    image: np.ndarray,
    masks: dict[int, np.ndarray],
    min_area: int,
    smooth_ratio: float,
    curve_iterations: int,
) -> np.ndarray:
    out = image.copy()
    for class_id, mask in sorted(masks.items()):
        if cv2.countNonZero(mask) == 0:
            continue
        color = CLASS_COLORS.get(class_id, (0, 174, 255))
        overlay = out.copy()
        overlay[mask > 0] = color
        out = cv2.addWeighted(overlay, 0.32, out, 0.68, 0)
        contours = contours_from_mask(mask, min_area, smooth_ratio, curve_iterations)
        if contours:
            cv2.polylines(out, contours, True, color, 3, cv2.LINE_AA)
    return out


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
