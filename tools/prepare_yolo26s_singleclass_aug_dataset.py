from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SOURCE = ROOT / "datasets" / "flood_yolo26_singlecls_empty_20260708"
DEFAULT_OUTPUT = ROOT / "datasets" / "flood_yolo26s_singlecls_empty_aug_20260709"
DEFAULT_GPU_ROOT = ROOT.as_posix()


@dataclass(frozen=True)
class LabelStats:
    nonempty: bool
    instances: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a YOLO segmentation dataset for YOLO26s-seg by collapsing all "
            "classes into one flood_water class and adding safe photometric augmentations."
        )
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--gpu-root",
        default=DEFAULT_GPU_ROOT,
        help=(
            "Project root used in data.yaml (defaults to this repository). "
            "Override with the destination project root before copying to another GPU PC."
        ),
    )
    parser.add_argument("--clean", action="store_true")
    parser.add_argument(
        "--positive-variants",
        default="bright,dark,contrast,warm,cool,blur,noise",
        help="Comma-separated augment variants for labeled train images.",
    )
    parser.add_argument(
        "--empty-variants",
        default="dark,contrast",
        help="Comma-separated augment variants for empty train images.",
    )
    parser.add_argument(
        "--include-hflip",
        action="store_true",
        help="Also add horizontal flips. Disabled by default for fixed CCTV geometry.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = Path(args.source)
    output_dir = Path(args.output_dir)
    if args.clean and output_dir.exists():
        assert_safe_clean_target(output_dir)
        shutil.rmtree(output_dir)

    pos_variants = parse_variants(args.positive_variants)
    empty_variants = parse_variants(args.empty_variants)
    if args.include_hflip:
        pos_variants.append("hflip")
        empty_variants.append("hflip")

    stats = {
        "original_images": 0,
        "original_labeled_images": 0,
        "original_empty_images": 0,
        "augmented_images": 0,
        "label_instances": 0,
    }
    manifest_rows: list[dict[str, str]] = []

    for split in ("train", "val"):
        image_src = source / "images" / split
        label_src = source / "labels" / split
        if not image_src.exists():
            raise SystemExit(f"missing source image dir: {image_src}")

        image_out = output_dir / "images" / split
        label_out = output_dir / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)

        for image_path in sorted(image_src.iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_path = label_src / f"{image_path.stem}.txt"
            collapsed = collapse_label(label_path)
            label_stats = write_label(label_out / f"{image_path.stem}.txt", collapsed)

            dst_image = image_out / f"{image_path.stem}{image_path.suffix.lower()}"
            shutil.copy2(image_path, dst_image)
            stats["original_images"] += 1
            stats["label_instances"] += label_stats.instances
            if label_stats.nonempty:
                stats["original_labeled_images"] += 1
            else:
                stats["original_empty_images"] += 1
            manifest_rows.append(
                row(split, "original", image_path, dst_image, label_out / f"{image_path.stem}.txt")
            )

            if split != "train":
                continue

            variants = pos_variants if label_stats.nonempty else empty_variants
            for variant in variants:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise SystemExit(f"failed to read image: {image_path}")
                aug_image, aug_label = augment(image, collapsed, variant)
                stem = f"{image_path.stem}__aug_{variant}"
                aug_image_path = image_out / f"{stem}.jpg"
                aug_label_path = label_out / f"{stem}.txt"
                cv2.imwrite(str(aug_image_path), aug_image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                aug_stats = write_label(aug_label_path, aug_label)
                stats["augmented_images"] += 1
                stats["label_instances"] += aug_stats.instances
                manifest_rows.append(row(split, variant, image_path, aug_image_path, aug_label_path))

    write_data_yaml(output_dir, args.gpu_root)
    write_local_yaml(output_dir)
    write_manifest(output_dir / "manifest.csv", manifest_rows)
    write_summary(output_dir / "README_yolo26s_training.md", output_dir, stats, args.gpu_root)

    print(f"output_dir: {output_dir.resolve()}")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"data yaml for GPU PC: {(output_dir / 'data.yaml').resolve()}")
    return 0


def parse_variants(raw: str) -> list[str]:
    allowed = {"bright", "dark", "contrast", "warm", "cool", "blur", "noise", "hflip"}
    variants = []
    for item in raw.split(","):
        value = item.strip()
        if not value:
            continue
        if value not in allowed:
            raise SystemExit(f"unknown augment variant '{value}'. allowed: {sorted(allowed)}")
        variants.append(value)
    return variants


def collapse_label(path: Path) -> str:
    if not path.exists():
        return ""
    lines = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 7 or len(parts[1:]) % 2:
            continue
        coords = []
        for value in parts[1:]:
            try:
                coords.append(f"{min(1.0, max(0.0, float(value))):.6f}")
            except ValueError:
                coords = []
                break
        if coords:
            lines.append("0 " + " ".join(coords))
    return "\n".join(lines)


def write_label(path: Path, content: str) -> LabelStats:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.strip()
    path.write_text((normalized + "\n") if normalized else "", encoding="utf-8")
    return LabelStats(nonempty=bool(normalized), instances=len(normalized.splitlines()) if normalized else 0)


def augment(image: np.ndarray, label: str, variant: str) -> tuple[np.ndarray, str]:
    if variant == "bright":
        return cv2.convertScaleAbs(image, alpha=1.0, beta=24), label
    if variant == "dark":
        return cv2.convertScaleAbs(image, alpha=0.92, beta=-18), label
    if variant == "contrast":
        return cv2.convertScaleAbs(image, alpha=1.18, beta=-10), label
    if variant == "warm":
        out = image.astype(np.int16)
        out[:, :, 0] -= 10
        out[:, :, 2] += 14
        return np.clip(out, 0, 255).astype(np.uint8), label
    if variant == "cool":
        out = image.astype(np.int16)
        out[:, :, 0] += 12
        out[:, :, 2] -= 8
        return np.clip(out, 0, 255).astype(np.uint8), label
    if variant == "blur":
        return cv2.GaussianBlur(image, (3, 3), 0), label
    if variant == "noise":
        rng = np.random.default_rng(seed=20260709)
        noise = rng.normal(0.0, 5.0, image.shape).astype(np.float32)
        out = image.astype(np.float32) + noise
        return np.clip(out, 0, 255).astype(np.uint8), label
    if variant == "hflip":
        return cv2.flip(image, 1), hflip_label(label)
    raise ValueError(f"unknown variant: {variant}")


def hflip_label(label: str) -> str:
    lines = []
    for raw_line in label.splitlines():
        parts = raw_line.split()
        flipped = ["0"]
        coords = [float(value) for value in parts[1:]]
        for index, value in enumerate(coords):
            flipped.append(f"{1.0 - value:.6f}" if index % 2 == 0 else f"{value:.6f}")
        lines.append(" ".join(flipped))
    return "\n".join(lines)


def write_data_yaml(output_dir: Path, gpu_root: str) -> None:
    gpu_dataset_path = Path(gpu_root.replace("\\", "/")) / "datasets" / output_dir.name
    (output_dir / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {gpu_dataset_path.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: flood_water",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_local_yaml(output_dir: Path) -> None:
    (output_dir / "data_local.yaml").write_text(
        "\n".join(
            [
                f"path: {output_dir.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: flood_water",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["split", "kind", "source_image", "image", "label"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, output_dir: Path, stats: dict[str, int], gpu_root: str) -> None:
    train_command = f"""python .\\tools\\train_yolo11_seg.py `
  --data .\\datasets\\{output_dir.name}\\data.yaml `
  --model yolo26s-seg.pt `
  --epochs 220 `
  --imgsz 928 `
  --batch 8 `
  --device 0 `
  --project .\\runs\\flood_yolo26s `
  --name flood_yolo26s_singlecls_empty_aug_e220_img928_b8 `
  --patience 70 `
  --workers 8 `
  --optimizer AdamW `
  --lr0 0.002 `
  --weight-decay 0.0005 `
  --single-cls `
  --mask-ratio 2 `
  --mosaic 0.35 `
  --close-mosaic 30 `
  --copy-paste 0.03 `
  --mixup 0.0 `
  --hsv-h 0.01 `
  --hsv-s 0.45 `
  --hsv-v 0.30 `
  --translate 0.06 `
  --scale 0.25 `
  --fliplr 0.0"""
    path.write_text(
        "\n".join(
            [
                "# YOLO26s Single-Class Flood Training",
                "",
                f"GPU PC project root: `{gpu_root}`",
                f"Dataset folder after copy: `{gpu_root}\\datasets\\{output_dir.name}`",
                "",
                "## Counts",
                "",
                *[f"- `{key}`: {value}" for key, value in stats.items()],
                "",
                "## Train Command",
                "",
                "```powershell",
                train_command,
                "```",
                "",
                "Notes:",
                "- `water` and `muddy_water` are collapsed into one `flood_water` class.",
                "- Validation images are not augmented, so validation remains a cleaner check.",
                "- Offline augmentation is photometric only by default to avoid polygon drift.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def row(split: str, kind: str, source_image: Path, image: Path, label: Path) -> dict[str, str]:
    return {
        "split": split,
        "kind": kind,
        "source_image": str(source_image),
        "image": str(image),
        "label": str(label),
    }


def assert_safe_clean_target(path: Path) -> None:
    resolved = path.resolve()
    root = ROOT.resolve()
    if resolved == root or root not in resolved.parents:
        raise SystemExit(f"refusing to clean path outside workspace: {resolved}")


if __name__ == "__main__":
    raise SystemExit(main())
