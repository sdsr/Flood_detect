from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.water_edge_segmenter import parse_polygons, surface_preset_polygons  # noqa: E402
from tools.build_auto_label_candidates import build_surface_mask, postprocess_mask  # noqa: E402
from tools.label_muddy_from_seed import cleanup_mask, threshold_muddy  # noqa: E402


COLORS = {
    "road": (255, 160, 30),
    "road_hsv": (220, 80, 255),
    "ade_water": (60, 220, 255),
    "clipseg": (90, 240, 110),
    "hsv": (200, 90, 255),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render foundation/pretrained segmentation labeling samples."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-dir", default="outputs/research/foundation_labeling_samples")
    parser.add_argument("--start-ms", type=float, default=0.0)
    parser.add_argument("--every-sec", type=float, default=20.0)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--frame-scale", type=float, default=0.45)
    parser.add_argument("--panel-width", type=int, default=360)
    parser.add_argument("--surface-preset", default="none")
    parser.add_argument("--surface-polygon", default=None)
    parser.add_argument("--forbid-polygon", default=None)
    parser.add_argument(
        "--methods",
        default="hsv,segformer-road,segformer-road-hsv,segformer-ade-water,clipseg",
        help=(
            "Comma-separated: hsv,segformer-road,segformer-road-hsv,"
            "segformer-ade-water,clipseg"
        ),
    )
    parser.add_argument("--cityscapes-model", default="nvidia/segformer-b0-finetuned-cityscapes-1024-1024")
    parser.add_argument("--ade-model", default="nvidia/segformer-b0-finetuned-ade-512-512")
    parser.add_argument("--clipseg-model", default="CIDAS/clipseg-rd64-refined")
    parser.add_argument(
        "--clipseg-prompts",
        default="muddy flood water,brown water,flooded road surface,road covered by water",
    )
    parser.add_argument("--clipseg-thr", type=float, default=0.35)
    parser.add_argument("--h-min", type=float, default=5.0)
    parser.add_argument("--h-max", type=float, default=65.0)
    parser.add_argument("--s-min", type=float, default=5.0)
    parser.add_argument("--s-max", type=float, default=150.0)
    parser.add_argument("--v-min", type=float, default=55.0)
    parser.add_argument("--v-max", type=float, default=240.0)
    parser.add_argument("--min-area", type=int, default=450)
    parser.add_argument("--color-open", type=int, default=1)
    parser.add_argument("--color-close", type=int, default=13)
    parser.add_argument("--merge-close", type=int, default=9)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    out_dir = Path(args.output_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    frames = read_sample_frames(args.source, args.start_ms, args.every_sec, args.frames, args.frame_scale)
    if not frames:
        raise SystemExit(f"no frames read from {args.source}")

    valid_polygons = merge_polygons(
        surface_preset_polygons(args.surface_preset),
        parse_polygons(args.surface_polygon),
    )
    forbid_polygons = parse_polygons(args.forbid_polygon)

    city_model = None
    city_processor = None
    if any(method in methods for method in ("segformer-road", "segformer-road-hsv")):
        city_processor, city_model = load_segformer(args.cityscapes_model)

    ade_model = None
    ade_processor = None
    if "segformer-ade-water" in methods:
        ade_processor, ade_model = load_segformer(args.ade_model)

    clipseg_bundle = load_clipseg(args.clipseg_model) if "clipseg" in methods else None

    rows = []
    for index, (pos_ms, frame) in enumerate(frames):
        surface_mask = build_surface_mask(frame.shape[:2], valid_polygons, forbid_polygons)
        panels = [label_panel(frame, f"original t={format_ms(pos_ms)}", args.panel_width)]

        hsv_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        if any(method in methods for method in ("hsv", "segformer-road-hsv")):
            hsv_mask = color_candidate(frame, surface_mask, args)
            if "hsv" in methods:
                panels.append(label_overlay_panel(frame, hsv_mask, COLORS["hsv"], "HSV muddy color", args.panel_width))

        road_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        if any(method in methods for method in ("segformer-road", "segformer-road-hsv")):
            road_mask = segformer_keyword_mask(city_processor, city_model, frame, ("road",))
            road_mask = cv2.bitwise_and(road_mask, surface_mask)
            road_mask = postprocess_mask(road_mask, args.min_area, args.merge_close, fill_holes=True)
            if "segformer-road" in methods:
                panels.append(
                    label_overlay_panel(frame, road_mask, COLORS["road"], "SegFormer road prior", args.panel_width)
                )

        if "segformer-road-hsv" in methods:
            road_hsv = cv2.bitwise_and(road_mask, hsv_mask)
            road_hsv = postprocess_mask(road_hsv, args.min_area, args.merge_close, fill_holes=False)
            panels.append(
                label_overlay_panel(frame, road_hsv, COLORS["road_hsv"], "SegFormer road + HSV", args.panel_width)
            )

        if "segformer-ade-water" in methods:
            ade_water = segformer_keyword_mask(
                ade_processor,
                ade_model,
                frame,
                ("water", "river", "sea", "lake", "pool"),
            )
            ade_water = cv2.bitwise_and(ade_water, surface_mask)
            ade_water = postprocess_mask(ade_water, args.min_area, args.merge_close, fill_holes=False)
            panels.append(
                label_overlay_panel(frame, ade_water, COLORS["ade_water"], "SegFormer ADE water", args.panel_width)
            )

        if "clipseg" in methods:
            clipseg_mask = predict_clipseg_mask(clipseg_bundle, frame, args)
            clipseg_mask = cv2.bitwise_and(clipseg_mask, surface_mask)
            clipseg_mask = postprocess_mask(clipseg_mask, args.min_area, args.merge_close, fill_holes=False)
            panels.append(label_overlay_panel(frame, clipseg_mask, COLORS["clipseg"], "CLIPSeg text prompt", args.panel_width))

        row = concat_panels(panels)
        rows.append(row)
        out_path = image_dir / f"sample_{index:03d}_{int(pos_ms):08d}ms.jpg"
        cv2.imwrite(str(out_path), row)
        print(f"saved row: {out_path}", flush=True)

    sheet = concat_rows(rows)
    sheet_path = out_dir / "contact_sheet.jpg"
    cv2.imwrite(str(sheet_path), sheet)
    print(f"saved contact sheet: {sheet_path.resolve()}", flush=True)
    return 0


def load_segformer(model_name: str):
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_name)
    model.eval()
    return processor, model


def load_clipseg(model_name: str):
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    processor = CLIPSegProcessor.from_pretrained(model_name)
    model = CLIPSegForImageSegmentation.from_pretrained(model_name)
    model.eval()
    return processor, model


def segformer_keyword_mask(processor, model, frame: np.ndarray, keywords: tuple[str, ...]) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from PIL import Image

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    resized = F.interpolate(logits, size=frame.shape[:2], mode="bilinear", align_corners=False)
    pred = resized.argmax(dim=1)[0].detach().cpu().numpy()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ids = [idx for idx, label in id2label.items() if any(keyword in label for keyword in keywords)]
    if not ids:
        return np.zeros(frame.shape[:2], dtype=np.uint8)
    return np.where(np.isin(pred, ids), 255, 0).astype(np.uint8)


def predict_clipseg_mask(bundle, frame: np.ndarray, args) -> np.ndarray:
    if bundle is None:
        return np.zeros(frame.shape[:2], dtype=np.uint8)

    import torch
    import torch.nn.functional as F
    from PIL import Image

    processor, model = bundle
    prompts = [prompt.strip() for prompt in args.clipseg_prompts.split(",") if prompt.strip()]
    if not prompts:
        return np.zeros(frame.shape[:2], dtype=np.uint8)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    inputs = processor(text=prompts, images=[image] * len(prompts), return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    scores = torch.sigmoid(logits)
    scores = scores.max(dim=0, keepdim=True).values.unsqueeze(0)
    resized = F.interpolate(scores, size=frame.shape[:2], mode="bilinear", align_corners=False)
    score_map = resized[0, 0].detach().cpu().numpy()
    return np.where(score_map >= args.clipseg_thr, 255, 0).astype(np.uint8)


def color_candidate(frame: np.ndarray, surface_mask: np.ndarray, args) -> np.ndarray:
    thresholds = (args.h_min, args.h_max, args.s_min, args.s_max, args.v_min, args.v_max)
    mask = threshold_muddy(frame, surface_mask, thresholds)
    mask = cleanup_mask(mask, min_area=args.min_area, open_kernel=args.color_open, close_kernel=args.color_close)
    return postprocess_mask(mask, args.min_area, args.merge_close, fill_holes=False)


def read_sample_frames(source: str, start_ms: float, every_sec: float, count: int, scale: float):
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"failed to open source: {source}")
    frames = []
    step_ms = max(1.0, every_sec * 1000.0)
    target = max(0.0, start_ms)
    while len(frames) < count:
        frame = None
        pos = None
        for offset in (0, 250, 500, 1000, 2000, 4000):
            cap.set(cv2.CAP_PROP_POS_MSEC, target + offset)
            ok, candidate = cap.read()
            if ok:
                frame = candidate
                pos = target + offset
                break
        target += step_ms
        if frame is None or pos is None:
            break
        frame = resize_frame(frame, scale)
        frames.append((pos, frame))
    cap.release()
    return frames


def resize_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    scale = max(0.1, min(1.0, float(scale)))
    if scale >= 0.999:
        return frame
    width = max(1, int(round(frame.shape[1] * scale)))
    height = max(1, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def merge_polygons(*items):
    merged = []
    for item in items:
        if item:
            merged.extend(item)
    return tuple(merged)


def label_overlay_panel(frame: np.ndarray, mask: np.ndarray, color, title: str, panel_width: int) -> np.ndarray:
    image = frame.copy()
    area = int(cv2.countNonZero(mask))
    if area > 0:
        overlay = image.copy()
        overlay[mask > 0] = color
        cv2.addWeighted(overlay, 0.38, image, 0.62, 0, image)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA)
    return label_panel(image, f"{title} area={area}", panel_width, color)


def label_panel(image: np.ndarray, title: str, panel_width: int, color=(255, 255, 255)) -> np.ndarray:
    resized = resize_to_width(image, panel_width)
    panel = cv2.copyMakeBorder(resized, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(panel, title[:70], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return panel


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def concat_panels(panels: list[np.ndarray]) -> np.ndarray:
    target_h = max(panel.shape[0] for panel in panels)
    padded = [pad_to_height(panel, target_h) for panel in panels]
    sep = np.full((target_h, 6, 3), 35, dtype=np.uint8)
    row = padded[0]
    for panel in padded[1:]:
        row = cv2.hconcat([row, sep, panel])
    return row


def concat_rows(rows: list[np.ndarray]) -> np.ndarray:
    target_w = max(row.shape[1] for row in rows)
    padded = [pad_to_width(row, target_w) for row in rows]
    sep = np.full((8, target_w, 3), 35, dtype=np.uint8)
    result = padded[0]
    for row in padded[1:]:
        result = cv2.vconcat([result, sep])
        result = cv2.vconcat([result, row])
    return result


def pad_to_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] >= height:
        return image
    pad = np.full((height - image.shape[0], image.shape[1], 3), 30, dtype=np.uint8)
    return cv2.vconcat([image, pad])


def pad_to_width(image: np.ndarray, width: int) -> np.ndarray:
    if image.shape[1] >= width:
        return image
    pad = np.full((image.shape[0], width - image.shape[1], 3), 30, dtype=np.uint8)
    return cv2.hconcat([image, pad])


def format_ms(ms: float) -> str:
    total = int(ms // 1000)
    return f"{total // 60:02d}:{total % 60:02d}"


if __name__ == "__main__":
    raise SystemExit(main())
