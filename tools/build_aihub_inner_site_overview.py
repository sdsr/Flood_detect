from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a representative contact sheet for AI Hub inner-flood CCTV sites."
    )
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--panel-width", type=int, default=640)
    parser.add_argument("--panel-height", type=int, default=420)
    parser.add_argument(
        "--font",
        type=Path,
        default=Path(r"C:\Windows\Fonts\malgun.ttf"),
    )
    return parser.parse_args()


def natural_key(path: Path) -> tuple:
    chunks: list[object] = []
    current = ""
    numeric = False
    for char in path.name:
        if char.isdigit() == numeric:
            current += char
            continue
        if current:
            chunks.append(int(current) if numeric else current.lower())
        current = char
        numeric = char.isdigit()
    if current:
        chunks.append(int(current) if numeric else current.lower())
    return tuple(chunks)


def image_files(folder: Path) -> list[Path]:
    return sorted(
        (path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=natural_key,
    )


def representative_image(site_dir: Path) -> tuple[Path, int, int]:
    event_dirs = sorted((path for path in site_dir.iterdir() if path.is_dir()), key=natural_key)
    if not event_dirs:
        raise FileNotFoundError(f"No event directories under {site_dir}")

    ranked_events: list[tuple[int, Path, list[Path]]] = []
    for event_dir in event_dirs:
        files = image_files(event_dir)
        if files:
            ranked_events.append((len(files), event_dir, files))
    if not ranked_events:
        raise FileNotFoundError(f"No source images under {site_dir}")

    # Prefer a well-populated event, then take its middle frame. Sparse or partially
    # extracted folders otherwise produce misleading first/last-frame samples.
    ranked_events.sort(key=lambda item: (-item[0], natural_key(item[1])))
    _, _, files = ranked_events[0]
    return files[len(files) // 2], len(event_dirs), sum(item[0] for item in ranked_events)


def fit_image(image: Image.Image, width: int, height: int) -> Image.Image:
    return ImageOps.fit(
        image.convert("RGB"),
        (width, height),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )


def text_font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def render_panel(
    image_path: Path,
    site_name: str,
    event_count: int,
    image_count: int,
    panel_width: int,
    panel_height: int,
    font_path: Path,
) -> Image.Image:
    caption_height = 72
    frame_height = panel_height - caption_height
    with Image.open(image_path) as source:
        frame = fit_image(source, panel_width, frame_height)
    panel = Image.new("RGB", (panel_width, panel_height), (18, 23, 29))
    panel.paste(frame, (0, caption_height))
    draw = ImageDraw.Draw(panel)
    title_font = text_font(font_path, 24)
    detail_font = text_font(font_path, 16)
    draw.text((14, 8), site_name, font=title_font, fill=(245, 247, 249))
    detail = f"events={event_count}  images={image_count}  sample={image_path.name}"
    draw.text((14, 42), detail, font=detail_font, fill=(182, 191, 199))
    return panel


def main() -> int:
    args = parse_args()
    if not args.source_root.is_dir():
        raise FileNotFoundError(args.source_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    panels: list[Image.Image] = []
    site_dirs = sorted((path for path in args.source_root.iterdir() if path.is_dir()), key=natural_key)
    for site_dir in site_dirs:
        sample_path, event_count, image_count = representative_image(site_dir)
        rows.append(
            {
                "site": site_dir.name,
                "event_count": event_count,
                "image_count": image_count,
                "representative_image": str(sample_path),
                "representative_relative_path": str(sample_path.relative_to(args.source_root)),
            }
        )
        panels.append(
            render_panel(
                sample_path,
                site_dir.name,
                event_count,
                image_count,
                args.panel_width,
                args.panel_height,
                args.font,
            )
        )

    manifest_path = args.output_dir / "site_overview_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    cols = max(1, args.cols)
    rows_count = (len(panels) + cols - 1) // cols
    sheet = Image.new(
        "RGB",
        (cols * args.panel_width, rows_count * args.panel_height),
        (34, 40, 47),
    )
    for index, panel in enumerate(panels):
        x = (index % cols) * args.panel_width
        y = (index // cols) * args.panel_height
        sheet.paste(panel, (x, y))

    sheet_path = args.output_dir / "all_inner_sites_overview.jpg"
    sheet.save(sheet_path, quality=91, optimize=True)
    print(f"sites={len(rows)}")
    print(f"manifest={manifest_path}")
    print(f"contact_sheet={sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
