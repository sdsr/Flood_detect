from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


DATA_ROOT = Path(
    r"D:\AI hub\135.부산시 침수위험 복합 데이터\3.개방데이터\1.데이터"
    r"\Training\01.원천데이터\TS\침수위험 지역 라벨링 데이터\02. 내수"
)
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "aihub_inner_water_review_pack"


CANDIDATES = [
    {
        "site": "78_동구_초량_제1지하차도",
        "event": "I__006_78^20230824-050000-20230824-060000",
        "frame": "000109",
        "confidence": "medium",
        "rain_10m": 9.0,
        "rain_1h": 32.0,
        "rain_3h": 82.0,
        "visual_verdict": "터널 입구를 가로지르는 얕은 유출수/고임 경계",
        "recommended_use": "초기·얕은 물 탐지 시 수동 water_area 폴리곤 후보",
    },
    {
        "site": "78_동구_초량_제1지하차도",
        "event": "I__006_78^20230824-050000-20230824-060000",
        "frame": "000139",
        "confidence": "medium",
        "rain_10m": 1.0,
        "rain_1h": 29.5,
        "rain_3h": 78.0,
        "visual_verdict": "터널 입구를 가로지르는 얕은 유출수/고임 경계",
        "recommended_use": "초기·얕은 물 탐지 시 수동 water_area 폴리곤 후보",
    },
    {
        "site": "78_동구_초량_제1지하차도",
        "event": "I__006_78^20230824-050000-20230824-060000",
        "frame": "000181",
        "confidence": "medium",
        "rain_10m": 0.5,
        "rain_1h": 20.5,
        "rain_3h": 68.0,
        "visual_verdict": "강우 후에도 이어지는 입구부 얕은 유출수",
        "recommended_use": "초기·얕은 물 탐지 시 수동 water_area 폴리곤 후보",
    },
    {
        "site": "127_사하구_장림동_334-5_고2",
        "event": "I__004_127^20230824-030000-20230824-040000",
        "frame": "000094",
        "confidence": "medium",
        "rain_10m": 6.5,
        "rain_1h": 29.0,
        "rain_3h": 29.0,
        "visual_verdict": "차로 가장자리·분리대 주변의 불규칙한 얕은 고임",
        "recommended_use": "차량 물튐 포함 시계열 확인 후 수동 water_area 후보",
    },
    {
        "site": "127_사하구_장림동_334-5_고2",
        "event": "I__004_127^20230824-030000-20230824-040000",
        "frame": "000109",
        "confidence": "medium",
        "rain_10m": 8.0,
        "rain_1h": 32.0,
        "rain_3h": 33.0,
        "visual_verdict": "차로 가장자리·분리대 주변의 불규칙한 얕은 고임",
        "recommended_use": "차량 물튐 포함 시계열 확인 후 수동 water_area 후보",
    },
    {
        "site": "79_동구_초량_제2지하차도",
        "event": "I__006_79^20230824-050000-20230824-060000",
        "frame": "000106",
        "confidence": "low-medium",
        "rain_10m": 10.0,
        "rain_1h": 32.5,
        "rain_3h": 82.5,
        "visual_verdict": "양 차로 수막/흐름 후보이나 IR 반사가 강함",
        "recommended_use": "별도 수동 검수; 확정 전에는 양성 학습 제외",
    },
    {
        "site": "79_동구_초량_제2지하차도",
        "event": "I__006_79^20230824-050000-20230824-060000",
        "frame": "000139",
        "confidence": "low-medium",
        "rain_10m": 1.0,
        "rain_1h": 29.5,
        "rain_3h": 78.0,
        "visual_verdict": "양 차로 수막/흐름 후보이나 IR 반사가 강함",
        "recommended_use": "별도 수동 검수; 확정 전에는 양성 학습 제외",
    },
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\malgunbd.ttf"):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def image_path(row: dict[str, object]) -> Path:
    event = str(row["event"])
    return DATA_ROOT / str(row["site"]) / event / f"{event}_{row['frame']}.jpg"


def write_manifest(rows: list[dict[str, object]]) -> None:
    fields = [
        "site",
        "event",
        "frame",
        "image_path",
        "existing_water_area_annotations",
        "confidence",
        "rain_10m",
        "rain_1h",
        "rain_3h",
        "visual_verdict",
        "recommended_use",
    ]
    with (OUT_DIR / "manual_water_area_review_candidates.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "image_path": str(image_path(row)),
                    "existing_water_area_annotations": 0,
                }
            )


def make_contact_sheet(rows: list[dict[str, object]]) -> None:
    panel_w, image_h, caption_h, cols = 640, 360, 112, 2
    panels: list[Image.Image] = []
    for index, row in enumerate(rows, 1):
        path = image_path(row)
        source = Image.open(path).convert("RGB")
        frame = ImageOps.fit(source, (panel_w, image_h), method=Image.Resampling.LANCZOS)
        panel = Image.new("RGB", (panel_w, caption_h + image_h), (17, 22, 29))
        panel.paste(frame, (0, caption_h))
        draw = ImageDraw.Draw(panel)
        color = (255, 196, 73) if row["confidence"] == "medium" else (255, 132, 92)
        draw.text(
            (12, 7),
            f"#{index} {row['site']} · frame {row['frame']}",
            font=load_font(20),
            fill="white",
        )
        draw.text(
            (12, 38),
            f"후보={row['confidence']} · 기존 water_area=0 · "
            f"강우 10m/1h/3h={row['rain_10m']}/{row['rain_1h']}/{row['rain_3h']} mm",
            font=load_font(16),
            fill=color,
        )
        draw.text((12, 68), str(row["visual_verdict"]), font=load_font(17), fill=(215, 225, 233))
        panels.append(panel)

    rows_count = math.ceil(len(panels) / cols)
    canvas = Image.new("RGB", (cols * panel_w, rows_count * (caption_h + image_h)), (29, 35, 43))
    for index, panel in enumerate(panels):
        canvas.paste(panel, ((index % cols) * panel_w, (index // cols) * (caption_h + image_h)))
    canvas.save(OUT_DIR / "manual_water_area_review_candidates.jpg", quality=93, optimize=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [str(image_path(row)) for row in CANDIDATES if not image_path(row).is_file()]
    if missing:
        raise FileNotFoundError("Missing candidate images:\n" + "\n".join(missing))
    write_manifest(CANDIDATES)
    make_contact_sheet(CANDIDATES)
    print(f"candidates={len(CANDIDATES)}")
    print(OUT_DIR / "manual_water_area_review_candidates.csv")
    print(OUT_DIR / "manual_water_area_review_candidates.jpg")


if __name__ == "__main__":
    main()
