from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy auto-labeled samples into a smaller manual review dataset."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--mode",
        choices=("all", "all-nonempty", "suspicious"),
        default="all-nonempty",
        help="Which samples to copy into the review queue.",
    )
    parser.add_argument(
        "--min-area-frac",
        type=float,
        default=0.02,
        help="Non-empty labels below this normalized polygon area are flagged as small/partial.",
    )
    parser.add_argument(
        "--fragment-lines",
        type=int,
        default=3,
        help="Labels with at least this many polygons are flagged as fragmented.",
    )
    parser.add_argument("--image-subdir", default="images")
    parser.add_argument("--label-subdir", default="labels")
    parser.add_argument("--preview-subdir", default="previews")
    parser.add_argument("--copy-mode", choices=("copy", "hardlink"), default="copy")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_dir = args.dataset / args.image_subdir
    label_dir = args.dataset / args.label_subdir
    preview_dir = args.dataset / args.preview_subdir
    if not image_dir.exists():
        raise SystemExit(f"image dir not found: {image_dir}")
    if not label_dir.exists():
        raise SystemExit(f"label dir not found: {label_dir}")

    out_image_dir = args.output_dir / "images"
    out_label_dir = args.output_dir / "labels"
    out_preview_dir = args.output_dir / "previews"
    for directory in (out_image_dir, out_label_dir, out_preview_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    copied = 0
    for image_path in sorted(iter_images(image_dir)):
        label_path = label_dir / f"{image_path.stem}.txt"
        lines, area = label_stats(label_path)
        reasons = review_reasons(
            image_path.stem,
            lines,
            area,
            min_area_frac=args.min_area_frac,
            fragment_lines=args.fragment_lines,
        )
        if not should_copy(args.mode, lines, reasons):
            continue

        place_file(image_path, out_image_dir / image_path.name, args.copy_mode)
        if label_path.exists():
            shutil.copy2(label_path, out_label_dir / label_path.name)
        else:
            (out_label_dir / f"{image_path.stem}.txt").write_text("", encoding="utf-8")

        preview_path = preview_dir / f"{image_path.stem}_labels.jpg"
        if preview_path.exists():
            shutil.copy2(preview_path, out_preview_dir / preview_path.name)

        rows.append(
            {
                "name": image_path.stem,
                "lines": lines,
                "area_frac": f"{area:.6f}",
                "reason": ";".join(reasons) if reasons else "nonempty_review",
            }
        )
        copied += 1

    write_data_yaml(args.output_dir)
    with (args.output_dir / "review_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["name", "lines", "area_frac", "reason"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"source={args.dataset}")
    print(f"output={args.output_dir.resolve()}")
    print(f"copied={copied}")
    return 0


def iter_images(image_dir: Path):
    for path in image_dir.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def label_stats(label_path: Path) -> tuple[int, float]:
    if not label_path.exists():
        return 0, 0.0
    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    area = 0.0
    for line in lines:
        parts = line.split()
        if len(parts) < 7:
            continue
        area += polygon_area([float(value) for value in parts[1:]])
    return len(lines), area


def polygon_area(values: list[float]) -> float:
    points = list(zip(values[0::2], values[1::2]))
    if len(points) < 3:
        return 0.0
    return abs(
        sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
        )
    ) / 2.0


def review_reasons(
    stem: str,
    lines: int,
    area: float,
    min_area_frac: float,
    fragment_lines: int,
) -> list[str]:
    reasons = []
    if lines == 0:
        reasons.append("empty")
    elif area < min_area_frac:
        reasons.append("small_or_partial")
    if lines >= fragment_lines:
        reasons.append("fragmented")
    if stem.startswith("yeongildae"):
        reasons.append("yeongildae_low_recall")
    if stem.startswith("ytn_flood"):
        reasons.append("ytn_domain_shift")
    return reasons


def should_copy(mode: str, lines: int, reasons: list[str]) -> bool:
    if mode == "all":
        return True
    if mode == "all-nonempty":
        return lines > 0
    if mode == "suspicious":
        return bool(reasons)
    raise ValueError(mode)


def place_file(src: Path, dst: Path, copy_mode: str) -> None:
    if dst.exists():
        dst.unlink()
    if copy_mode == "hardlink":
        try:
            dst.hardlink_to(src)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_data_yaml(dataset_dir: Path) -> None:
    (dataset_dir / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {dataset_dir.resolve().as_posix()}",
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
