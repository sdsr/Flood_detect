from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


FIELDS = {
    "rain_10m": re.compile(rb'"10m_rainfall"\s*:\s*(null|-?\d+(?:\.\d+)?)'),
    "rain_1h": re.compile(rb'"1hr_rainfall"\s*:\s*(null|-?\d+(?:\.\d+)?)'),
    "rain_3h": re.compile(rb'"3hr_rainfall"\s*:\s*(null|-?\d+(?:\.\d+)?)'),
    "gutter_level": re.compile(rb'"gutter_level"\s*:\s*(null|-?\d+(?:\.\d+)?)'),
    "gutter_height": re.compile(rb'"gutter_height"\s*:\s*(null|-?\d+(?:\.\d+)?)'),
}

WIDE_SITES = {
    "60_남구_동아건업_앞_고1",
    "71_남구_이마트_문현점_앞_고2",
    "76_동구_좌천동_1119-2_고1",
    "77_동구_좌천동_1119-2_고2",
    "78_동구_초량_제1지하차도",
    "79_동구_초량_제2지하차도",
    "127_사하구_장림동_334-5_고2",
    "134_서구_RB모더스_인근_고1",
    "163_중구_중앙동_5가_8-2_고2",
    "171_해운대구_우동_1291-33_고1",
    "172_해운대구_우동_1291-33_고2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mine likely unlabeled water frames from AI Hub inner-flood metadata."
    )
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--label-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--per-site", type=int, default=6)
    parser.add_argument("--samples-per-event", type=int, default=5)
    parser.add_argument("--page-size", type=int, default=12)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--font", type=Path, default=Path(r"C:\Windows\Fonts\malgun.ttf"))
    return parser.parse_args()


def extract_number(raw: bytes, pattern: re.Pattern[bytes]) -> float | None:
    match = pattern.search(raw)
    if not match or match.group(1) == b"null":
        return None
    return float(match.group(1))


def row_from_json(path: Path, label_root: Path, source_root: Path) -> dict[str, object] | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    relative = path.relative_to(label_root)
    if len(relative.parts) < 3:
        return None
    values = {name: extract_number(raw, pattern) for name, pattern in FIELDS.items()}
    level = values["gutter_level"]
    height = values["gutter_height"]
    overflow = level - height if level is not None and height is not None else None
    image_relative = relative.with_suffix(".jpg")
    image_path = source_root / image_relative
    return {
        "site": relative.parts[0],
        "event": relative.parts[1],
        "view_group": "wide_cctv" if relative.parts[0] in WIDE_SITES else "closeup_sensor",
        "json_path": str(path),
        "image_path": str(image_path),
        "relative_image_path": str(image_relative),
        "image_exists": image_path.is_file(),
        **values,
        "gutter_overflow": overflow,
        "has_water_area_label": (
            b'"category_id":5' in raw or b'"category_id": 5' in raw
        ),
    }


def event_better(candidate: dict[str, object], current: dict[str, object]) -> bool:
    candidate_key = (
        float(candidate["gutter_overflow"] if candidate["gutter_overflow"] is not None else -1e9),
        float(candidate["rain_10m"] or 0.0),
        float(candidate["rain_1h"] or 0.0),
    )
    current_key = (
        float(current["gutter_overflow"] if current["gutter_overflow"] is not None else -1e9),
        float(current["rain_10m"] or 0.0),
        float(current["rain_1h"] or 0.0),
    )
    return candidate_key > current_key


def select_balanced(
    rows: list[dict[str, object]],
    key,
    per_site: int,
    predicate=lambda row: True,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row["image_exists"] and predicate(row):
            grouped[str(row["site"])].append(row)
    selected: list[dict[str, object]] = []
    for site_rows in grouped.values():
        site_rows.sort(key=key, reverse=True)
        selected.extend(site_rows[:per_site])
    selected.sort(key=key, reverse=True)
    return selected


def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def render_panel(row: dict[str, object], width: int, height: int, font_path: Path) -> Image.Image:
    caption_height = 82
    with Image.open(str(row["image_path"])) as image:
        contained = ImageOps.contain(
            image.convert("RGB"),
            (width, height - caption_height),
            Image.Resampling.LANCZOS,
        )
    frame = Image.new("RGB", (width, height - caption_height), (12, 15, 18))
    frame.paste(contained, ((width - contained.width) // 2, (frame.height - contained.height) // 2))
    panel = Image.new("RGB", (width, height), (18, 23, 29))
    panel.paste(frame, (0, caption_height))
    draw = ImageDraw.Draw(panel)
    label_flag = " water_area=L" if row["has_water_area_label"] else " unlabeled"
    draw.text(
        (12, 7),
        f"{row['site']} · {row['view_group']}{label_flag}",
        font=load_font(font_path, 21),
        fill=(245, 247, 249),
    )
    overflow = row["gutter_overflow"]
    overflow_text = "NA" if overflow is None else f"{float(overflow):.1f}"
    detail = (
        f"overflow={overflow_text}  rain10={float(row['rain_10m'] or 0):.1f}  "
        f"rain1h={float(row['rain_1h'] or 0):.1f}  {Path(str(row['image_path'])).name}"
    )
    draw.text((12, 45), detail, font=load_font(font_path, 14), fill=(183, 193, 201))
    return panel


def make_pages(
    rows: list[dict[str, object]],
    output_dir: Path,
    prefix: str,
    page_size: int,
    cols: int,
    font_path: Path,
) -> list[Path]:
    panel_width, panel_height = 640, 440
    page_paths: list[Path] = []
    row_count = (page_size + cols - 1) // cols
    for page_index, offset in enumerate(range(0, len(rows), page_size), start=1):
        chunk = rows[offset : offset + page_size]
        sheet = Image.new(
            "RGB",
            (cols * panel_width, row_count * panel_height),
            (34, 40, 47),
        )
        for index, row in enumerate(chunk):
            panel = render_panel(row, panel_width, panel_height, font_path)
            sheet.paste(panel, ((index % cols) * panel_width, (index // cols) * panel_height))
        path = output_dir / f"{prefix}_{page_index:02d}.jpg"
        sheet.save(path, quality=91, optimize=True)
        page_paths.append(path)
    return page_paths


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_by_event: dict[tuple[str, str], dict[str, object]] = {}
    scanned = 0
    for site_dir in (path for path in args.label_root.iterdir() if path.is_dir()):
        for event_dir in (path for path in site_dir.iterdir() if path.is_dir()):
            json_paths = sorted(event_dir.glob("*.json"))
            if not json_paths:
                continue
            sample_count = min(max(1, args.samples_per_event), len(json_paths))
            if sample_count == 1:
                indices = [len(json_paths) // 2]
            else:
                indices = [
                    round(index * (len(json_paths) - 1) / (sample_count - 1))
                    for index in range(sample_count)
                ]
            for index in dict.fromkeys(indices):
                path = json_paths[index]
                scanned += 1
                row = row_from_json(path, args.label_root, args.source_root)
                if row is None:
                    continue
                event_key = (str(row["site"]), str(row["event"]))
                current = best_by_event.get(event_key)
                if current is None or event_better(row, current):
                    best_by_event[event_key] = row

    event_rows = list(best_by_event.values())
    overflow_rows = select_balanced(
        event_rows,
        key=lambda row: float(row["gutter_overflow"] if row["gutter_overflow"] is not None else -1e9),
        per_site=args.per_site,
        predicate=lambda row: row["gutter_overflow"] is not None and float(row["gutter_overflow"]) >= 0,
    )
    rain_rows = select_balanced(
        event_rows,
        key=lambda row: (
            float(row["rain_10m"] or 0.0),
            float(row["rain_1h"] or 0.0),
            float(row["rain_3h"] or 0.0),
        ),
        per_site=args.per_site,
        predicate=lambda row: float(row["rain_10m"] or 0.0) > 0,
    )

    write_csv(args.output_dir / "event_peak_metadata.csv", event_rows)
    write_csv(args.output_dir / "overflow_ranked.csv", overflow_rows)
    write_csv(args.output_dir / "rain_ranked.csv", rain_rows)
    overflow_pages = make_pages(
        overflow_rows,
        args.output_dir,
        "overflow_candidates",
        args.page_size,
        args.cols,
        args.font,
    )
    rain_pages = make_pages(
        rain_rows,
        args.output_dir,
        "rain_candidates",
        args.page_size,
        args.cols,
        args.font,
    )
    print(f"json_scanned={scanned}")
    print(f"events={len(event_rows)} overflow_candidates={len(overflow_rows)} rain_candidates={len(rain_rows)}")
    print("overflow_pages=" + ",".join(path.name for path in overflow_pages))
    print("rain_pages=" + ",".join(path.name for path in rain_pages))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
