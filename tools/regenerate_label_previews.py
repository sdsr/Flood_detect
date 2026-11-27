from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.manual_label_server import IMAGE_SUFFIXES, render_label_preview  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regenerate per-image preview JPGs from YOLO segmentation labels."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--image-subdir", default="images")
    parser.add_argument("--label-subdir", default="labels")
    parser.add_argument("--preview-subdir", default="previews")
    parser.add_argument(
        "--clean-stale",
        action="store_true",
        help="Remove preview JPGs that no longer have a matching source image.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset = args.dataset
    image_dir = dataset / args.image_subdir
    label_dir = dataset / args.label_subdir
    preview_dir = dataset / args.preview_subdir
    if not image_dir.exists():
        raise SystemExit(f"image dir not found: {image_dir}")
    if not label_dir.exists():
        raise SystemExit(f"label dir not found: {label_dir}")
    preview_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SystemExit(f"no images found in: {image_dir}")

    image_stems = {path.stem for path in images}
    written = 0
    nonempty = 0
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            label_path.write_text("", encoding="utf-8")
        if label_path.read_text(encoding="utf-8").strip():
            nonempty += 1
        preview_path = preview_dir / f"{image_path.stem}_labels.jpg"
        render_label_preview(image_path, label_path, preview_path)
        written += 1

    removed = 0
    if args.clean_stale:
        for preview_path in preview_dir.glob("*_labels.jpg"):
            stem = preview_path.name[: -len("_labels.jpg")]
            if stem not in image_stems:
                preview_path.unlink()
                removed += 1

    print(f"dataset={dataset.resolve()}")
    print(f"images={len(images)} nonempty_labels={nonempty} previews_written={written} stale_removed={removed}")
    print(f"preview_dir={preview_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
