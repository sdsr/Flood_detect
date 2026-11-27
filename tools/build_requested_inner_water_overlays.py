from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(
    r"D:\AI hub\135.부산시 침수위험 복합 데이터\3.개방데이터\1.데이터"
    r"\Training\01.원천데이터\TS\침수위험 지역 라벨링 데이터\02. 내수"
)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "requested_inner_water_overlays"


ROWS = [
    {
        "site": "7_동래화신타운 인근",
        "event": "I__030_7^20230916-110000_20230916-120000",
        "frame": "000001",
        "status": "none",
        "verdict": "강우·얇은 수막뿐, 독립된 고임 경계 없음",
        "action": "hard_negative",
        "polygons": [],
    },
    {
        "site": "60_남구_동아건업_앞_고1",
        "event": "I__001_60^20230901-000000-20230901-010000",
        "frame": "000097",
        "status": "none",
        "verdict": "우측 연석 유출수 가능성은 있으나 젖은 노면과 구분 불가",
        "action": "hard_negative",
        "polygons": [],
    },
    {
        "site": "71_남구_이마트_문현점_앞_고2",
        "event": "I__001_71^20230901-000000-20230901-010000",
        "frame": "000085",
        "status": "none",
        "verdict": "렌즈 빗방울·반사광뿐, 고임이나 차량 물살 없음",
        "action": "hard_negative",
        "polygons": [],
    },
    {
        "site": "76_동구_좌천동_1119-2_고1",
        "event": "I__004_76^20230824-030000-20230824-040000",
        "frame": "000037",
        "status": "review",
        "verdict": "우측 횡방향 도로의 얕은 시트 유출수 후보",
        "action": "manual_review_before_label",
        # Conservative review polygon: exclude the central road reflection.
        "polygons": [
            [(1026, 330), (1279, 330), (1279, 602), (1190, 604),
             (1122, 568), (1077, 522), (1047, 468), (1028, 405)],
        ],
    },
    {
        "site": "77_동구_좌천동_1119-2_고2",
        "event": "I__003_77^20230824-020000-20230824-030000",
        "frame": "000178",
        "status": "none",
        "verdict": "폭우와 노면 반사만 확인, water_area 경계 없음",
        "action": "hard_negative",
        "polygons": [],
    },
    {
        "site": "127_사하구_장림동_334-5_고2",
        "event": "I__004_127^20230824-030000-20230824-040000",
        "frame": "000094",
        "status": "review",
        "verdict": "좌측 차로 가장자리의 얕은 고임 후보",
        "action": "manual_review_before_label",
        # Two conservative patches on the left carriageway; exclude yellow glare.
        "polygons": [
            [(155, 940), (188, 850), (232, 758), (322, 690), (420, 672),
             (510, 718), (557, 802), (552, 888), (514, 954), (430, 1005),
             (320, 1023), (178, 1023)],
            [(431, 319), (552, 323), (631, 367), (672, 430), (684, 498),
             (661, 554), (616, 607), (558, 650), (507, 627), (472, 575),
             (446, 508), (433, 421)],
        ],
    },
    {
        "site": "134_서구_RB모더스_인근_고1",
        "event": "I__041_134^20230917-070000-20230917-080000",
        "frame": "000100",
        "status": "none",
        "verdict": "젖은 노면과 차량·신호 반사뿐",
        "action": "hard_negative",
        "polygons": [],
    },
    {
        "site": "163_중구_중앙동_5가_8-2_고2",
        "event": "I__041_163^20230917-070000-20230917-080000",
        "frame": "000082",
        "status": "none",
        "verdict": "도로는 젖은 노면; 좌측 항만 수면은 침수 타깃 아님",
        "action": "hard_negative",
        "polygons": [],
    },
    {
        "site": "171_해운대구_우동_1291-33_고1",
        "event": "I__031_171^20230916-120000-20230916-130000",
        "frame": "000181",
        "status": "none",
        "verdict": "빗물 수막·반사만 있고 고임 경계 없음",
        "action": "hard_negative",
        "polygons": [],
    },
    {
        "site": "172_해운대구_우동_1291-33_고2",
        "event": "I__032_172^20230916-130000-20230916-140000",
        "frame": "000001",
        "status": "none",
        "verdict": "젖은 노면이나 배수 정상, 고임 없음",
        "action": "hard_negative",
        "polygons": [],
    },
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["malgunbd.ttf", "malgun.ttf"] if bold else ["malgun.ttf", "malgunbd.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(str(Path(r"C:\Windows\Fonts") / name), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def source_path(row: dict[str, object]) -> Path:
    event = str(row["event"])
    return ROOT / str(row["site"]) / event / f"{event}_{row['frame']}.jpg"


def overlay_one(row: dict[str, object], index: int) -> Path:
    path = source_path(row)
    source = Image.open(path).convert("RGBA")
    width, height = source.size
    mask_layer = Image.new("RGBA", source.size, (0, 0, 0, 0))
    mask_draw = ImageDraw.Draw(mask_layer)

    for polygon in row["polygons"]:
        mask_draw.polygon(polygon, fill=(255, 155, 25, 92), outline=(255, 211, 77, 255), width=7)
    composed = Image.alpha_composite(source, mask_layer).convert("RGB")

    header_h = max(118, int(round(height * 0.115)))
    canvas = Image.new("RGB", (width, height + header_h), (15, 20, 27))
    canvas.paste(composed, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    status = str(row["status"])
    if status == "review":
        status_text = "제안 water_area · 수동 검토 필요"
        status_color = (255, 182, 45)
    else:
        status_text = "water_area 없음 · 라벨 금지"
        status_color = (255, 103, 103)

    draw.text((18, 10), f"{index:02d}  {row['site']}", font=font(27, bold=True), fill="white")
    draw.text((18, 48), status_text, font=font(22, bold=True), fill=status_color)
    draw.text((18, 80), str(row["verdict"]), font=font(18), fill=(210, 221, 230))
    draw.text(
        (width - 18, 18),
        f"frame {row['frame']} · official water_area=0",
        font=font(16),
        anchor="ra",
        fill=(160, 174, 186),
    )

    output_path = OUT / "individual" / f"{index:02d}_{row['site']}_{row['frame']}_overlay.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94, optimize=True)
    return output_path


def make_contact_sheet(outputs: list[Path]) -> Path:
    panel_w, panel_h, cols = 640, 570, 2
    legend_h = 104
    panels: list[Image.Image] = []
    for path in outputs:
        panel = ImageOps.fit(Image.open(path).convert("RGB"), (panel_w, panel_h), Image.Resampling.LANCZOS)
        panels.append(panel)

    rows_count = math.ceil(len(panels) / cols)
    sheet = Image.new("RGB", (cols * panel_w, legend_h + rows_count * panel_h), (26, 32, 40))
    draw = ImageDraw.Draw(sheet)
    draw.text((18, 12), "요청 10개 지점 · water_area 검수 오버레이", font=font(29, bold=True), fill="white")
    draw.text(
        (18, 54),
        "주황 = 제안 후보(정답 라벨 아님, 수동 검토 필요)   빨강 문구 = 물 경계 없음 / hard negative",
        font=font(19),
        fill=(220, 226, 232),
    )
    for idx, panel in enumerate(panels):
        x = (idx % cols) * panel_w
        y = legend_h + (idx // cols) * panel_h
        sheet.paste(panel, (x, y))

    output_path = OUT / "requested_10sites_water_area_review.jpg"
    sheet.save(output_path, quality=93, optimize=True)
    return output_path


def write_manifest(outputs: list[Path]) -> Path:
    output_path = OUT / "requested_10sites_water_area_review.csv"
    fields = [
        "site", "event", "frame", "source_image", "overlay_image",
        "official_water_area_annotations", "review_status", "verdict", "training_action",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, overlay in zip(ROWS, outputs, strict=True):
            writer.writerow(
                {
                    "site": row["site"],
                    "event": row["event"],
                    "frame": row["frame"],
                    "source_image": str(source_path(row)),
                    "overlay_image": str(overlay),
                    "official_water_area_annotations": 0,
                    "review_status": row["status"],
                    "verdict": row["verdict"],
                    "training_action": row["action"],
                }
            )
    return output_path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [str(source_path(row)) for row in ROWS if not source_path(row).is_file()]
    if missing:
        raise FileNotFoundError("Missing source images:\n" + "\n".join(missing))
    outputs = [overlay_one(row, index) for index, row in enumerate(ROWS, 1)]
    sheet = make_contact_sheet(outputs)
    manifest = write_manifest(outputs)
    print(f"individual_overlays={len(outputs)}")
    print(sheet)
    print(manifest)


if __name__ == "__main__":
    main()
