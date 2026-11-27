from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare dry and peak-rain frames from an AI Hub candidate manifest."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--font", type=Path, default=Path(r"C:\Windows\Fonts\malgun.ttf"))
    parser.add_argument("--panel-width", type=int, default=720)
    parser.add_argument("--panel-height", type=int, default=460)
    return parser.parse_args()


def number(value: object) -> float:
    try:
        return float(value) if value not in {None, ""} else 0.0
    except (TypeError, ValueError):
        return 0.0


def rain_score(row: dict[str, str]) -> float:
    return max(
        number(row.get("rain_10m")),
        number(row.get("rain_1h")) / 6.0,
        number(row.get("rain_3h")) / 18.0,
    )


def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def fit_letterbox(image: Image.Image, width: int, height: int) -> Image.Image:
    contained = ImageOps.contain(image.convert("RGB"), (width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), (12, 15, 18))
    x = (width - contained.width) // 2
    y = (height - contained.height) // 2
    canvas.paste(contained, (x, y))
    return canvas


def render_panel(
    row: dict[str, str],
    tag: str,
    width: int,
    height: int,
    font_path: Path,
) -> Image.Image:
    caption_height = 76
    with Image.open(row["image_path"]) as image:
        frame = fit_letterbox(image, width, height - caption_height)
    panel = Image.new("RGB", (width, height), (18, 23, 29))
    panel.paste(frame, (0, caption_height))
    draw = ImageDraw.Draw(panel)
    draw.text(
        (12, 7),
        f"{row['site']} · {tag}",
        font=load_font(font_path, 23),
        fill=(245, 247, 249),
    )
    detail = (
        f"rain10={number(row.get('rain_10m')):.1f}  "
        f"rain1h={number(row.get('rain_1h')):.1f}  "
        f"rain3h={number(row.get('rain_3h')):.1f}  {row['source_filename']}"
    )
    draw.text((12, 43), detail, font=load_font(font_path, 15), fill=(183, 193, 201))
    return panel


def main() -> int:
    args = parse_args()
    with args.manifest.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row["candidate_role"] == "hard_negative_review"]

    by_site: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_site[row["site"]].append(row)

    pairs: list[tuple[dict[str, str], dict[str, str]]] = []
    for site, site_rows in by_site.items():
        site_rows.sort(key=lambda row: (rain_score(row), row["event"]))
        dry = site_rows[0]
        wet = site_rows[-1]
        pairs.append((dry, wet))
    pairs.sort(key=lambda pair: pair[0]["site"])

    sheet = Image.new(
        "RGB",
        (args.panel_width * 2, args.panel_height * len(pairs)),
        (34, 40, 47),
    )
    for index, (dry, wet) in enumerate(pairs):
        sheet.paste(
            render_panel(dry, "dry/low-rain reference", args.panel_width, args.panel_height, args.font),
            (0, index * args.panel_height),
        )
        sheet.paste(
            render_panel(wet, "peak-rain candidate", args.panel_width, args.panel_height, args.font),
            (args.panel_width, index * args.panel_height),
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=91, optimize=True)
    print(f"sites={len(pairs)}")
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
