from __future__ import annotations

import argparse
import base64
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


TARGET_CLASSES = {
    4: ("water_side", (40, 210, 245)),
    5: ("water_area", (245, 170, 40)),
}


@dataclass
class RenderedSample:
    group: str
    site: str
    source_name: str
    output_path: Path
    counts: dict[int, int]
    area_ratios: dict[int, float]
    danger_level: object


def read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode image: {path}")
    return image


def write_image(path: Path, image: np.ndarray, jpeg_quality: int = 94) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    ok, encoded = cv2.imencode(suffix, image, params)
    if not ok:
        raise ValueError(f"Unable to encode image: {path}")
    encoded.tofile(str(path))


def infer_image_path(json_path: Path, data: dict) -> Path:
    parts = list(json_path.parts)
    try:
        training_index = parts.index("Training")
    except ValueError as exc:
        raise ValueError(f"Expected Training in path: {json_path}") from exc

    relative = Path(*parts[training_index + 4 :]).with_suffix(".jpg")
    training_root = Path(*parts[: training_index + 1])
    image_path = (
        training_root
        / "01.원천데이터"
        / "TS"
        / "침수위험 지역 라벨링 데이터"
        / relative
    )
    if image_path.exists():
        return image_path

    file_name = data.get("images", [{}])[0].get("file_name")
    if file_name:
        fallback = image_path.with_name(file_name)
        if fallback.exists():
            return fallback
    raise FileNotFoundError(f"Matching source image not found for {json_path}\nTried: {image_path}")


def normalize_polygons(segmentation: object) -> list[np.ndarray]:
    if not isinstance(segmentation, list) or not segmentation:
        return []
    raw_polygons = segmentation if isinstance(segmentation[0], list) else [segmentation]
    polygons: list[np.ndarray] = []
    for raw in raw_polygons:
        if not isinstance(raw, list) or len(raw) < 6 or len(raw) % 2:
            continue
        points = np.asarray(raw, dtype=np.float32).reshape(-1, 2)
        polygons.append(np.rint(points).astype(np.int32))
    return polygons


def group_from_path(path: Path) -> tuple[str, str]:
    if "01. 외수" in path.parts:
        marker = "01. 외수"
        group = "EXTERNAL"
    elif "02. 내수" in path.parts:
        marker = "02. 내수"
        group = "INLAND"
    else:
        return "UNKNOWN", path.parent.parent.name
    index = path.parts.index(marker)
    site = path.parts[index + 1] if len(path.parts) > index + 1 else path.parent.parent.name
    return group, site


def put_label(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float,
) -> None:
    thickness = max(1, int(round(scale * 2)))
    font_scale = max(0.45, scale * 0.58)
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    x = max(3, min(origin[0], image.shape[1] - tw - 10))
    y = max(th + 8, min(origin[1], image.shape[0] - baseline - 5))
    cv2.rectangle(image, (x - 3, y - th - 5), (x + tw + 5, y + baseline + 4), (12, 16, 20), -1)
    cv2.rectangle(image, (x - 3, y - th - 5), (x + tw + 5, y + baseline + 4), color, thickness)
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (245, 248, 250),
        thickness,
        cv2.LINE_AA,
    )


def add_header(
    image: np.ndarray,
    group: str,
    site: str,
    source_name: str,
    danger_level: object,
    counts: dict[int, int],
    area_ratios: dict[int, float],
) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max(0.8, min(1.45, w / 1280.0))
    header_h = int(round(96 * scale))
    result = cv2.copyMakeBorder(
        image, header_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 23, 29)
    )
    title = f"{group} | danger_level={danger_level} | {source_name}"
    detail = (
        f"water_side: {counts[4]} ({area_ratios[4]:.1f}% px)   "
        f"water_area: {counts[5]} ({area_ratios[5]:.1f}% px)"
    )
    font_scale = 0.64 * scale
    thickness = max(1, int(round(1.5 * scale)))
    cv2.putText(
        result,
        title[:100],
        (int(18 * scale), int(31 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (242, 245, 247),
        thickness,
        cv2.LINE_AA,
    )
    cv2.putText(
        result,
        detail,
        (int(18 * scale), int(61 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale * 0.9,
        (212, 220, 226),
        thickness,
        cv2.LINE_AA,
    )
    legend_x = int(18 * scale)
    legend_y = int(80 * scale)
    for category_id in (4, 5):
        name, color = TARGET_CLASSES[category_id]
        cv2.rectangle(
            result,
            (legend_x, legend_y - int(10 * scale)),
            (legend_x + int(16 * scale), legend_y + int(4 * scale)),
            color,
            -1,
        )
        cv2.putText(
            result,
            name,
            (legend_x + int(23 * scale), legend_y + int(3 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.7,
            (235, 239, 242),
            max(1, thickness),
            cv2.LINE_AA,
        )
        legend_x += int(150 * scale)
    site_id = site.split("_", 1)[0]
    site_x = min(w - int(18 * scale), legend_x + int(10 * scale))
    cv2.putText(
        result,
        f"site_id={site_id}",
        (site_x, legend_y + int(3 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale * 0.7,
        (172, 184, 193),
        max(1, thickness),
        cv2.LINE_AA,
    )
    return result


def render_sample(json_path: Path, output_path: Path) -> RenderedSample:
    data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    image_path = infer_image_path(json_path, data)
    image = read_image(image_path)
    h, w = image.shape[:2]
    overlay = image.copy()
    outlines: list[tuple[int, np.ndarray, str, tuple[int, int]]] = []
    counts: dict[int, int] = defaultdict(int)
    areas: dict[int, float] = defaultdict(float)

    for annotation in data.get("annotations", []):
        category_id = annotation.get("category_id")
        if category_id not in TARGET_CLASSES:
            continue
        polygons = normalize_polygons(annotation.get("segmentation"))
        if not polygons:
            continue
        counts[category_id] += 1
        areas[category_id] += float(annotation.get("area") or 0.0)
        name, color = TARGET_CLASSES[category_id]
        for polygon in polygons:
            clipped = polygon.copy()
            clipped[:, 0] = np.clip(clipped[:, 0], 0, w - 1)
            clipped[:, 1] = np.clip(clipped[:, 1], 0, h - 1)
            cv2.fillPoly(overlay, [clipped], color, lineType=cv2.LINE_AA)
            x, y, _, _ = cv2.boundingRect(clipped)
            outlines.append((category_id, clipped, name, (x + 8, y + 28)))

    blended = cv2.addWeighted(overlay, 0.35, image, 0.65, 0)
    scale = max(0.75, min(1.5, w / 1280.0))
    line_thickness = max(2, int(round(3 * scale)))
    instance_numbers: dict[int, int] = defaultdict(int)
    for category_id, polygon, name, label_origin in outlines:
        _, color = TARGET_CLASSES[category_id]
        cv2.polylines(blended, [polygon], True, color, line_thickness, cv2.LINE_AA)
        instance_numbers[category_id] += 1
        put_label(
            blended,
            f"{name} #{instance_numbers[category_id]}",
            label_origin,
            color,
            scale,
        )

    group, site = group_from_path(json_path)
    danger_level = data.get("info", {}).get("danger_level")
    pixel_count = float(w * h)
    area_ratios = {
        category_id: 100.0 * areas[category_id] / pixel_count for category_id in TARGET_CLASSES
    }
    rendered = add_header(
        blended,
        group,
        site,
        image_path.name,
        danger_level,
        counts,
        area_ratios,
    )
    write_image(output_path, rendered)
    return RenderedSample(
        group=group,
        site=site,
        source_name=image_path.name,
        output_path=output_path,
        counts={category_id: counts[category_id] for category_id in TARGET_CLASSES},
        area_ratios=area_ratios,
        danger_level=danger_level,
    )


def make_contact_sheet(samples: list[RenderedSample], output_path: Path, panel_width: int) -> None:
    panels: list[np.ndarray] = []
    for sample in samples:
        image = read_image(sample.output_path)
        resized_h = max(1, int(round(image.shape[0] * panel_width / image.shape[1])))
        panels.append(cv2.resize(image, (panel_width, resized_h), interpolation=cv2.INTER_AREA))
    target_h = max(panel.shape[0] for panel in panels)
    padded = [
        cv2.copyMakeBorder(
            panel,
            0,
            target_h - panel.shape[0],
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(18, 23, 29),
        )
        for panel in panels
    ]
    separator = np.full((target_h, 8, 3), (42, 50, 58), dtype=np.uint8)
    sheet = padded[0]
    for panel in padded[1:]:
        sheet = cv2.hconcat([sheet, separator, panel])
    write_image(output_path, sheet, jpeg_quality=91)


def make_inline_fragment(sheet_paths: dict[str, Path], output_path: Path) -> None:
    def data_url(group: str) -> str:
        encoded = base64.b64encode(sheet_paths[group].read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    fragment = f'''<div id="aihub-water-overlay-comparison">
  <style>
    #aihub-water-overlay-comparison {{ display: grid; gap: 1.25rem; color: var(--foreground); }}
    #aihub-water-overlay-comparison figure {{ display: grid; gap: 0.5rem; margin: 0; }}
    #aihub-water-overlay-comparison .group-label {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.5rem; }}
    #aihub-water-overlay-comparison .group-label h3 {{ margin: 0; }}
    #aihub-water-overlay-comparison img {{ display: block; width: 100%; height: auto; }}
    #aihub-water-overlay-comparison figcaption {{ color: var(--muted-foreground); }}
  </style>
  <figure>
    <div class="group-label"><h3>내수 CCTV</h3><span class="text-small text-muted">연산5동 행정복지센터 인근 · 3장</span></div>
    <img src="{data_url('INLAND')}" alt="내수 CCTV 세 장에 파란색 water_area 폴리곤을 오버레이한 비교 이미지. water_side 폴리곤은 없다.">
    <figcaption class="text-small">파랑: water_area · 노랑: water_side · 세 샘플 모두 water_side 0개</figcaption>
  </figure>
  <figure>
    <div class="group-label"><h3>외수 CCTV</h3><span class="text-small text-muted">수영강 · 온천교 · 학장교 · 3장</span></div>
    <img src="{data_url('EXTERNAL')}" alt="외수 하천 CCTV 세 장에 파란색 water_area와 노란색 water_side 폴리곤을 오버레이한 비교 이미지.">
    <figcaption class="text-small">파랑: 실제 수면 water_area · 노랑: 강변과 둔치 water_side</figcaption>
  </figure>
</div>
'''
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(fragment, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render AI Hub water_side/water_area COCO polygons over their source CCTV images."
    )
    parser.add_argument("json_paths", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--panel-width", type=int, default=640)
    parser.add_argument("--html-out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    counters: dict[str, int] = defaultdict(int)
    rendered_by_group: dict[str, list[RenderedSample]] = defaultdict(list)

    for json_path in args.json_paths:
        data = json.loads(json_path.read_text(encoding="utf-8-sig"))
        group, _ = group_from_path(json_path)
        counters[group] += 1
        source_name = data.get("images", [{}])[0].get("file_name", json_path.stem)
        short_group = {"INLAND": "inland", "EXTERNAL": "external"}.get(group, "unknown")
        output_path = args.out_dir / f"{short_group}_{counters[group]:02d}_{Path(source_name).stem}.jpg"
        sample = render_sample(json_path, output_path)
        rendered_by_group[group].append(sample)
        print(
            json.dumps(
                {
                    "output": str(output_path),
                    "group": sample.group,
                    "site": sample.site,
                    "danger_level": sample.danger_level,
                    "water_side_count": sample.counts[4],
                    "water_area_count": sample.counts[5],
                    "water_side_area_percent": round(sample.area_ratios[4], 2),
                    "water_area_area_percent": round(sample.area_ratios[5], 2),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    sheet_paths: dict[str, Path] = {}
    for group, samples in rendered_by_group.items():
        short_group = {"INLAND": "inland", "EXTERNAL": "external"}.get(group, "unknown")
        sheet_path = args.out_dir / f"{short_group}_contact_sheet.jpg"
        make_contact_sheet(samples, sheet_path, args.panel_width)
        sheet_paths[group] = sheet_path
        print(f"contact_sheet={sheet_path}", flush=True)
    if args.html_out:
        missing = {"INLAND", "EXTERNAL"} - sheet_paths.keys()
        if missing:
            raise ValueError(f"HTML comparison requires both groups; missing: {sorted(missing)}")
        make_inline_fragment(sheet_paths, args.html_out)
        print(f"html_fragment={args.html_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
