from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create large QA contact sheets from image/label/preview folders."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--preview-subdir", default="previews")
    parser.add_argument("--label-subdir", default="labels")
    parser.add_argument("--thumb-width", type=int, default=800)
    parser.add_argument("--thumb-height", type=int, default=450)
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--empty-per-group", type=int, default=6)
    return parser.parse_args()


def group_name(base: str) -> str:
    if base.startswith("hakpa_harbor"):
        return "hakpa_harbor"
    if base.startswith("yeongildae"):
        return "yeongildae"
    if base.startswith("ytn_flood"):
        return "ytn_flood"
    return "other"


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


def label_stats(label_path: Path) -> tuple[int, float]:
    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    area = 0.0
    for line in lines:
        parts = line.split()
        if len(parts) < 7:
            continue
        area += polygon_area([float(value) for value in parts[1:]])
    return len(lines), area


def make_pages(
    items: list[dict],
    output_dir: Path,
    prefix: str,
    cols: int,
    rows: int,
    thumb_width: int,
    thumb_height: int,
) -> list[Path]:
    page_paths: list[Path] = []
    per_page = cols * rows
    for offset in range(0, len(items), per_page):
        chunk = items[offset : offset + per_page]
        sheet = np.full((rows * thumb_height, cols * thumb_width, 3), 255, np.uint8)

        for index, item in enumerate(chunk):
            image = cv2.imread(str(item["preview"]))
            if image is None:
                continue
            image = cv2.resize(image, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
            caption = (
                f"{item['base']} | {item['group']} | "
                f"labels={item['lines']} area={item['area']:.3f}"
            )
            cv2.rectangle(image, (0, 0), (thumb_width, 36), (0, 0, 0), -1)
            cv2.putText(
                image,
                caption,
                (8, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            y = (index // cols) * thumb_height
            x = (index % cols) * thumb_width
            sheet[y : y + thumb_height, x : x + thumb_width] = image

        page_path = output_dir / f"{prefix}_{offset // per_page + 1:02d}.jpg"
        cv2.imwrite(str(page_path), sheet)
        page_paths.append(page_path)
    return page_paths


def main() -> int:
    args = parse_args()
    label_dir = args.dataset / args.label_subdir
    preview_dir = args.dataset / args.preview_subdir
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for label_path in sorted(label_dir.glob("*.txt")):
        lines, area = label_stats(label_path)
        base = label_path.stem
        rows.append(
            {
                "base": base,
                "group": group_name(base),
                "lines": lines,
                "area": area,
                "preview": preview_dir / f"{base}_labels.jpg",
            }
        )

    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["base", "group", "lines", "area"])
        writer.writeheader()
        writer.writerows(
            {key: item[key] for key in ["base", "group", "lines", "area"]} for item in rows
        )

    nonempty = [item for item in rows if item["lines"] > 0]
    empty = [item for item in rows if item["lines"] == 0]
    empty_sample: list[dict] = []
    for group in ["hakpa_harbor", "yeongildae", "ytn_flood", "other"]:
        empty_sample.extend([item for item in empty if item["group"] == group][: args.empty_per_group])

    nonempty_pages = make_pages(
        nonempty,
        args.output_dir,
        "nonempty_labels",
        args.cols,
        args.rows,
        args.thumb_width,
        args.thumb_height,
    )
    empty_pages = make_pages(
        empty_sample,
        args.output_dir,
        "empty_samples",
        args.cols,
        args.rows,
        args.thumb_width,
        args.thumb_height,
    )

    print(f"dataset={args.dataset}")
    print(f"output={args.output_dir}")
    print(f"nonempty={len(nonempty)} empty={len(empty)} total={len(rows)}")
    print("pages=" + ",".join(path.name for path in nonempty_pages + empty_pages))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
