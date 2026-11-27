from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


CATEGORY_NAMES = {
    1: "driveway",
    2: "pole",
    3: "pier",
    4: "water_side",
    5: "water_area",
    6: "rain_gutter",
}


@dataclass(frozen=True)
class SiteRule:
    tier: str
    view_type: str
    include: bool
    use: str
    reason: str


SITE_RULES: dict[str, SiteRule] = {
    "1_정보지하차도 인근": SiteRule(
        "D", "gutter_closeup", False, "exclude", "배수구 중심 근접 하향 시야; 현재 광각 도로 CCTV와 도메인 차이가 큼"
    ),
    "2_연산5동 행정복지센터 인근": SiteRule(
        "AUX", "road_closeup_positive", True, "positive_auxiliary", "내수 water_area 양성 마스크가 있는 유일한 실질 후보군; 광각이 아니므로 보조 학습만"
    ),
    "3_기아오토큐 협신자동차서비스": SiteRule(
        "D", "gutter_closeup", False, "exclude", "배수구와 연석 근접 시야; 광각 CCTV 일반화 기여가 낮음"
    ),
    "4_하나로한의원 인근": SiteRule(
        "D", "gutter_closeup", False, "exclude", "배수구 중심 근접 시야; 물 대신 연석·노면 질감 편향 위험"
    ),
    "5_SK 토곡주유소 인근": SiteRule(
        "D", "gutter_closeup", False, "exclude", "보도와 배수구 중심으로 실제 도로 침수 면적이 작음"
    ),
    "6_더샵파크시티 아파트 인근": SiteRule(
        "D", "gutter_closeup", False, "exclude", "배수구 근접 시야; 현재 배포 카메라 구도와 불일치"
    ),
    "7_동래화신타운 인근": SiteRule(
        "D", "gutter_closeup", False, "exclude", "연석·화분·배수구 중심의 특수 근접 시야"
    ),
    "60_남구_동아건업_앞_고1": SiteRule(
        "A", "wide_road", True, "primary_hard_negative", "차도 원근과 보행로가 함께 보이는 광각 고정 CCTV"
    ),
    "71_남구_이마트_문현점_앞_고2": SiteRule(
        "A", "wide_intersection", True, "primary_hard_negative", "대형 교차로와 차량·차선·횡단보도가 보이는 대표 광각 시야"
    ),
    "76_동구_좌천동_1119-2_고1": SiteRule(
        "A", "wide_road", True, "primary_hard_negative", "현재 학습 영상과 유사한 도심 도로·교차로 시야"
    ),
    "77_동구_좌천동_1119-2_고2": SiteRule(
        "B", "wide_road_night", True, "primary_hard_negative", "야간 강우·헤드라이트 반사가 많지만 렌즈 흐림이 커서 후순위"
    ),
    "78_동구_초량_제1지하차도": SiteRule(
        "C", "underpass_entrance", True, "special_hard_negative", "IR·흑백 지하차도 진입부; 서비스 범위에 지하차도가 있을 때 조건부 사용"
    ),
    "79_동구_초량_제2지하차도": SiteRule(
        "C", "underpass_ramp", True, "special_hard_negative", "IR·흑백 지하차도 경사로; 현재 컬러 교차로 모델에는 도메인 차이가 큼"
    ),
    "127_사하구_장림동_334-5_고2": SiteRule(
        "A", "wide_road", True, "primary_hard_negative", "현재 학습 영상과 유사한 차량 많은 도심 다차로 광각 시야"
    ),
    "134_서구_RB모더스_인근_고1": SiteRule(
        "B", "wide_intersection", True, "primary_hard_negative", "우천 유리·교차로·차량 반사가 함께 있어 오탐 억제에 유용"
    ),
    "163_중구_중앙동_5가_8-2_고2": SiteRule(
        "B", "wide_road", True, "primary_hard_negative", "넓은 차도와 정차 차량이 보이지만 프레임 내 항만 물은 ROI 검수 필요"
    ),
    "171_해운대구_우동_1291-33_고1": SiteRule(
        "B", "wide_road_night", True, "primary_hard_negative", "야간 젖은 노면과 강한 조명 반사; water_area 오라벨은 반드시 제외"
    ),
    "172_해운대구_우동_1291-33_고2": SiteRule(
        "B", "wide_road_night", True, "primary_hard_negative", "동일 도로의 다른 각도·야간 반사 조건으로 일반화에 유용"
    ),
}


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
# The full 57,496-file profile found category 5 only in these two folders:
# 15 usable close-up positives in site 2 and one corrupt/misplaced label in 171.
POSITIVE_SCAN_SITES = {
    "2_연산5동 행정복지센터 인근",
    "171_해운대구_우동_1291-33_고1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a compact, review-first AI Hub inner-flood CCTV training candidate manifest."
    )
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--label-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--wet-per-site", type=int, default=6)
    parser.add_argument("--dry-per-site", type=int, default=4)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--font", type=Path, default=Path(r"C:\Windows\Fonts\malgun.ttf"))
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


def source_images(event_dir: Path) -> list[Path]:
    return sorted(
        (path for path in event_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=natural_key,
    )


def load_annotation(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def number(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def summarize_annotation(data: dict | None) -> dict[str, object]:
    if not data:
        return {
            "danger_level": None,
            "rain_10m": None,
            "rain_1h": None,
            "rain_3h": None,
            "annotation_categories": "",
            "water_area_count": 0,
            "water_area_area_ratio": 0.0,
            "image_metadata_filename": "",
        }
    info = data.get("info") or {}
    annotations = data.get("annotations") or []
    categories = sorted({int(item.get("category_id")) for item in annotations if item.get("category_id") is not None})
    water_annotations = [item for item in annotations if item.get("category_id") == 5]
    images = data.get("images") or [{}]
    image_meta = images[0] if images else {}
    width = number(image_meta.get("width")) or 0.0
    height = number(image_meta.get("height")) or 0.0
    image_area = width * height
    water_area = sum(number(item.get("area")) or 0.0 for item in water_annotations)
    return {
        "danger_level": info.get("danger_level"),
        "rain_10m": number(info.get("10m_rainfall")),
        "rain_1h": number(info.get("1hr_rainfall")),
        "rain_3h": number(info.get("3hr_rainfall")),
        "annotation_categories": ",".join(CATEGORY_NAMES.get(item, str(item)) for item in categories),
        "water_area_count": len(water_annotations),
        "water_area_area_ratio": water_area / image_area if image_area else 0.0,
        "image_metadata_filename": image_meta.get("file_name") or "",
    }


def candidate_for_image(
    image_path: Path,
    source_root: Path,
    label_root: Path,
    rule: SiteRule,
    role: str,
    label_quality: str,
    selection_reason: str,
) -> dict[str, object]:
    relative_image = image_path.relative_to(source_root)
    label_path = label_root / relative_image.with_suffix(".json")
    data = load_annotation(label_path)
    summary = summarize_annotation(data)
    metadata_name = str(summary["image_metadata_filename"])
    filename_matches = not metadata_name or metadata_name == image_path.name
    return {
        "site": relative_image.parts[0],
        "event": relative_image.parts[1],
        "tier": rule.tier,
        "view_type": rule.view_type,
        "site_use": rule.use,
        "candidate_role": role,
        "label_quality": label_quality,
        "needs_manual_review": True,
        "selection_reason": selection_reason,
        "image_path": str(image_path),
        "label_path": str(label_path),
        "relative_image_path": str(relative_image),
        "relative_label_path": str(relative_image.with_suffix(".json")),
        "source_filename": image_path.name,
        "metadata_filename": metadata_name,
        "metadata_filename_matches": filename_matches,
        **summary,
    }


def representative_candidates(
    site_dir: Path,
    source_root: Path,
    label_root: Path,
    rule: SiteRule,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for event_dir in sorted((path for path in site_dir.iterdir() if path.is_dir()), key=natural_key):
        images = source_images(event_dir)
        if not images:
            continue
        image_path = images[len(images) // 2]
        rows.append(
            candidate_for_image(
                image_path,
                source_root,
                label_root,
                rule,
                "event_representative",
                "unreviewed",
                "시간 중복을 줄이기 위해 이벤트당 중앙 프레임 1장",
            )
        )
    return rows


def rain_score(row: dict[str, object]) -> float:
    return max(
        float(row.get("rain_10m") or 0.0),
        float(row.get("rain_1h") or 0.0) / 6.0,
        float(row.get("rain_3h") or 0.0) / 18.0,
    )


def evenly_spaced(rows: list[dict[str, object]], count: int) -> list[dict[str, object]]:
    if count <= 0 or not rows:
        return []
    if len(rows) <= count:
        return rows
    if count == 1:
        return [rows[len(rows) // 2]]
    indices = [round(index * (len(rows) - 1) / (count - 1)) for index in range(count)]
    return [rows[index] for index in indices]


def select_negative_review_rows(
    representatives: list[dict[str, object]], wet_count: int, dry_count: int
) -> list[dict[str, object]]:
    eligible = [row for row in representatives if int(row.get("water_area_count") or 0) == 0]
    wet = [row for row in eligible if rain_score(row) > 0.0]
    dry = [row for row in eligible if rain_score(row) <= 0.0]
    wet.sort(key=lambda row: (-rain_score(row), str(row["event"])))
    dry.sort(key=lambda row: str(row["event"]))
    selected_wet = wet[:wet_count]
    selected_dry = evenly_spaced(dry, dry_count)
    selected_ids = {str(row["image_path"]) for row in selected_wet + selected_dry}
    result: list[dict[str, object]] = []
    for row in selected_wet + selected_dry:
        item = dict(row)
        item["candidate_role"] = "hard_negative_review"
        item["label_quality"] = "confirm_no_flood_before_empty_label"
        item["selection_reason"] = (
            "우천·젖은 노면·조명 반사 오탐 억제 후보" if rain_score(item) > 0 else "건조 도로 기본 음성 후보"
        )
        result.append(item)
    assert len(selected_ids) == len(result)
    return result


def positive_rows_for_site(
    site_name: str,
    source_root: Path,
    label_root: Path,
    rule: SiteRule,
) -> list[dict[str, object]]:
    label_site = label_root / site_name
    source_site = source_root / site_name
    rows: list[dict[str, object]] = []
    if not label_site.is_dir():
        return rows
    for label_path in label_site.rglob("*.json"):
        try:
            raw = label_path.read_bytes()
        except OSError:
            continue
        if b'"category_id":5' not in raw and b'"category_id": 5' not in raw:
            continue
        data = load_annotation(label_path)
        summary = summarize_annotation(data)
        if int(summary["water_area_count"] or 0) == 0:
            continue
        relative = label_path.relative_to(label_site)
        image_path = source_site / relative.with_suffix(".jpg")
        if not image_path.is_file():
            continue
        metadata_name = str(summary["image_metadata_filename"])
        filename_mismatch = bool(metadata_name and metadata_name != image_path.name)
        suspicious_site = site_name.startswith("171_")
        if suspicious_site or filename_mismatch:
            quality = "reject_suspected_mislabel"
            role = "label_error_do_not_train"
            reason = "젖은 도로 전체를 물로 표시했거나 JSON metadata filename이 원본과 불일치"
        else:
            quality = "manual_polygon_qa_required"
            role = "positive_manual_review"
            reason = "실제 내수 water_area 폴리곤; 경계가 거칠어 수동 검수 후 사용"
        rows.append(
            candidate_for_image(
                image_path,
                source_root,
                label_root,
                rule,
                role,
                quality,
                reason,
            )
        )
    rows.sort(key=lambda row: str(row["relative_image_path"]))
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"Cannot infer fields for empty CSV: {path}")
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def make_selected_site_sheet(
    rows_by_site: dict[str, list[dict[str, object]]],
    output_path: Path,
    cols: int,
    font_path: Path,
) -> None:
    panel_w, panel_h, caption_h = 640, 420, 78
    panels: list[Image.Image] = []
    for site_name, rows in rows_by_site.items():
        rule = SITE_RULES[site_name]
        positive = [row for row in rows if row["candidate_role"] == "positive_manual_review"]
        wet_negative = [row for row in rows if row["candidate_role"] == "hard_negative_review" and rain_score(row) > 0]
        chosen = positive[0] if positive else (wet_negative[0] if wet_negative else rows[0])
        image_path = Path(str(chosen["image_path"]))
        with Image.open(image_path) as image:
            frame = ImageOps.fit(
                image.convert("RGB"),
                (panel_w, panel_h - caption_h),
                method=Image.Resampling.LANCZOS,
            )
        panel = Image.new("RGB", (panel_w, panel_h), (18, 23, 29))
        panel.paste(frame, (0, caption_h))
        draw = ImageDraw.Draw(panel)
        draw.text((14, 7), f"[{rule.tier}] {site_name}", font=font(font_path, 23), fill=(245, 247, 249))
        detail = f"{rule.view_type} · {chosen['candidate_role']} · rain1h={chosen.get('rain_1h')}"
        draw.text((14, 43), detail, font=font(font_path, 16), fill=(184, 194, 201))
        panels.append(panel)

    row_count = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * panel_w, row_count * panel_h), (34, 40, 47))
    for index, panel in enumerate(panels):
        sheet.paste(panel, ((index % cols) * panel_w, (index // cols) * panel_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=91, optimize=True)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    available_sites = {path.name for path in args.source_root.iterdir() if path.is_dir()}
    missing_rules = available_sites - SITE_RULES.keys()
    missing_data = SITE_RULES.keys() - available_sites
    if missing_rules or missing_data:
        raise ValueError(f"Site rule mismatch: unclassified={sorted(missing_rules)} missing={sorted(missing_data)}")

    site_rows: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []
    candidates_by_site: dict[str, list[dict[str, object]]] = {}

    for site_name, rule in SITE_RULES.items():
        site_rows.append(
            {
                "site": site_name,
                "include": rule.include,
                "selection_group": (
                    "auxiliary_positive"
                    if rule.use == "positive_auxiliary"
                    else ("main_wide_cctv" if rule.include else "exclude_closeup")
                ),
                "tier": rule.tier,
                "view_type": rule.view_type,
                "recommended_use": rule.use,
                "reason": rule.reason,
            }
        )
        if not rule.include:
            continue
        selected: list[dict[str, object]] = []
        if rule.use != "positive_auxiliary":
            representative_rows = representative_candidates(
                args.source_root / site_name,
                args.source_root,
                args.label_root,
                rule,
            )
            selected = select_negative_review_rows(
                representative_rows,
                args.wet_per_site,
                args.dry_per_site,
            )
        positives = (
            positive_rows_for_site(
                site_name,
                args.source_root,
                args.label_root,
                rule,
            )
            if site_name in POSITIVE_SCAN_SITES
            else []
        )
        combined = positives + selected
        candidates.extend(combined)
        candidates_by_site[site_name] = combined

    site_csv = args.output_dir / "selected_sites.csv"
    candidate_csv = args.output_dir / "training_candidate_manifest.csv"
    write_csv(site_csv, site_rows)
    write_csv(candidate_csv, candidates)
    sheet_path = args.output_dir / "selected_inner_cctv_views.jpg"
    wide_candidates_by_site = {
        site_name: rows
        for site_name, rows in candidates_by_site.items()
        if SITE_RULES[site_name].use != "positive_auxiliary"
    }
    make_selected_site_sheet(wide_candidates_by_site, sheet_path, args.cols, args.font)

    role_counts: dict[str, int] = {}
    for row in candidates:
        role = str(row["candidate_role"])
        role_counts[role] = role_counts.get(role, 0) + 1
    summary = {
        "selected_wide_cctv_sites": sum(1 for row in site_rows if row["selection_group"] == "main_wide_cctv"),
        "auxiliary_positive_sites": sum(1 for row in site_rows if row["selection_group"] == "auxiliary_positive"),
        "excluded_closeup_sites": sum(1 for row in site_rows if row["selection_group"] == "exclude_closeup"),
        "candidate_frames": len(candidates),
        "candidate_roles": role_counts,
        "policy": {
            "direct_training": "none",
            "positive": "수동 폴리곤 검수 후 flood_water로 변환",
            "negative": "침수 없음 확인 후 빈 YOLO segmentation label 생성",
            "split": "카메라/이벤트 단위 group split 필수",
        },
    }
    summary_path = args.output_dir / "selection_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False))
    print(f"sites={site_csv}")
    print(f"manifest={candidate_csv}")
    print(f"contact_sheet={sheet_path}")
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
