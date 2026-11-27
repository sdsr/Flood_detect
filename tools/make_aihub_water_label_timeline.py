from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show labeled and adjacent unlabeled frames around AI Hub water_area positives."
    )
    parser.add_argument("--source-event", required=True, type=Path)
    parser.add_argument("--label-event", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pad", type=int, default=6)
    parser.add_argument("--page-size", type=int, default=20)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--font", type=Path, default=Path(r"C:\Windows\Fonts\malgun.ttf"))
    return parser.parse_args()


def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def has_water_label(label_path: Path) -> bool:
    try:
        raw = label_path.read_bytes()
    except OSError:
        return False
    return b'"category_id":5' in raw or b'"category_id": 5' in raw


def render_panel(image_path: Path, labeled: bool, font_path: Path) -> Image.Image:
    width, height, caption_h = 480, 330, 50
    with Image.open(image_path) as image:
        frame = ImageOps.contain(
            image.convert("RGB"),
            (width, height - caption_h),
            Image.Resampling.LANCZOS,
        )
    panel = Image.new("RGB", (width, height), (18, 23, 29))
    panel.paste(frame, ((width - frame.width) // 2, caption_h + (height - caption_h - frame.height) // 2))
    draw = ImageDraw.Draw(panel)
    state = "water_area LABEL" if labeled else "NO water_area label"
    color = (46, 204, 113) if labeled else (245, 185, 66)
    draw.rectangle((0, 0, width, caption_h), fill=(18, 23, 29))
    draw.text((10, 5), image_path.name, font=load_font(font_path, 14), fill=(241, 244, 246))
    draw.text((10, 27), state, font=load_font(font_path, 15), fill=color)
    return panel


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(args.source_event.glob("*.jpg"))
    states = [has_water_label(args.label_event / f"{image.stem}.json") for image in images]
    positive_indices = [index for index, state in enumerate(states) if state]
    if not positive_indices:
        raise ValueError("No water_area labels found in event")
    start = max(0, min(positive_indices) - args.pad)
    end = min(len(images), max(positive_indices) + args.pad + 1)
    selected = list(zip(images[start:end], states[start:end]))

    rows = (args.page_size + args.cols - 1) // args.cols
    page_paths: list[Path] = []
    for page_index, offset in enumerate(range(0, len(selected), args.page_size), start=1):
        chunk = selected[offset : offset + args.page_size]
        sheet = Image.new("RGB", (args.cols * 480, rows * 330), (34, 40, 47))
        for index, (image_path, labeled) in enumerate(chunk):
            panel = render_panel(image_path, labeled, args.font)
            sheet.paste(panel, ((index % args.cols) * 480, (index // args.cols) * 330))
        page_path = args.output_dir / f"timeline_{page_index:02d}.jpg"
        sheet.save(page_path, quality=91, optimize=True)
        page_paths.append(page_path)

    unlabeled_inside = sum(
        not states[index] for index in range(min(positive_indices), max(positive_indices) + 1)
    )
    print(f"event_images={len(images)} labeled={sum(states)}")
    print(
        f"labeled_span={min(positive_indices)}..{max(positive_indices)} "
        f"unlabeled_inside_span={unlabeled_inside} selected={len(selected)}"
    )
    print("pages=" + ",".join(str(path) for path in page_paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
