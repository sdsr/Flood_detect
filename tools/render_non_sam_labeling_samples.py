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
from tools.build_auto_label_candidates import (  # noqa: E402
    build_surface_mask,
    load_yolo,
    parse_class_ids,
    postprocess_mask,
    predict_yolo_mask,
)
from tools.label_muddy_from_seed import (  # noqa: E402
    cleanup_mask,
    make_odd_kernel,
    threshold_muddy,
)


COLORS = {
    "yolo11": (0, 170, 255),
    "color": (200, 90, 255),
    "grabcut": (60, 220, 120),
    "yoloe": (0, 215, 255),
    "gdino_grabcut": (255, 130, 50),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render side-by-side original and non-SAM labeling method samples."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-dir", default="outputs/research/non_sam_labeling_samples")
    parser.add_argument("--start-ms", type=float, default=0.0)
    parser.add_argument("--every-sec", type=float, default=20.0)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--frame-scale", type=float, default=0.55)
    parser.add_argument("--panel-width", type=int, default=420)
    parser.add_argument("--surface-preset", default="none")
    parser.add_argument("--surface-polygon", default=None)
    parser.add_argument("--forbid-polygon", default=None)
    parser.add_argument(
        "--methods",
        default="yolo11,color,grabcut,yoloe,gdino-grabcut",
        help="Comma-separated: yolo11,color,grabcut,yoloe,gdino-grabcut",
    )

    parser.add_argument("--yolo-model", default="models/flood_seg/yeongildae_hakpa_muddy_v4_yolo11_e30_img512_best.pt")
    parser.add_argument("--yolo-conf", type=float, default=0.20)
    parser.add_argument("--yolo-imgsz", type=int, default=512)
    parser.add_argument("--yolo-device", default="cpu")
    parser.add_argument("--yolo-classes", default="1")

    parser.add_argument("--h-min", type=float, default=8.0)
    parser.add_argument("--h-max", type=float, default=48.0)
    parser.add_argument("--s-min", type=float, default=12.0)
    parser.add_argument("--s-max", type=float, default=190.0)
    parser.add_argument("--v-min", type=float, default=45.0)
    parser.add_argument("--v-max", type=float, default=235.0)
    parser.add_argument("--min-area", type=int, default=700)
    parser.add_argument("--color-open", type=int, default=3)
    parser.add_argument("--color-close", type=int, default=11)
    parser.add_argument("--merge-close", type=int, default=7)

    parser.add_argument("--yoloe-model", default="yoloe-11s-seg.pt")
    parser.add_argument("--yoloe-conf", type=float, default=0.01)
    parser.add_argument("--yoloe-prompts", default="water,flood,puddle,brown muddy water,flooded road")

    parser.add_argument("--gdino-model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--gdino-text", default="muddy water. flood water. puddle. flooded road.")
    parser.add_argument("--gdino-box-thr", type=float, default=0.20)
    parser.add_argument("--gdino-text-thr", type=float, default=0.20)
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

    yolo = load_yolo(args.yolo_model) if "yolo11" in methods else None
    yolo_classes = parse_class_ids(args.yolo_classes)
    yoloe = load_yoloe(args) if "yoloe" in methods else None
    gdino_bundle = load_gdino(args) if "gdino-grabcut" in methods else None

    rows = []
    for index, (pos_ms, frame) in enumerate(frames):
        surface_mask = build_surface_mask(frame.shape[:2], valid_polygons, forbid_polygons)
        base = label_panel(frame, f"original t={format_ms(pos_ms)}", args.panel_width)
        panels = [base]

        yolo_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        if "yolo11" in methods:
            yolo_mask = predict_yolo_mask(
                yolo=yolo,
                frame=frame,
                conf=args.yolo_conf,
                imgsz=args.yolo_imgsz,
                device=args.yolo_device,
                classes=yolo_classes,
            )
            yolo_mask = cv2.bitwise_and(yolo_mask, surface_mask)
            panels.append(label_overlay_panel(frame, yolo_mask, COLORS["yolo11"], "YOLO11 trained", args.panel_width))

        color_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        if "color" in methods or "grabcut" in methods:
            color_mask = color_candidate(frame, surface_mask, args)
            if "color" in methods:
                panels.append(label_overlay_panel(frame, color_mask, COLORS["color"], "HSV color + road ROI", args.panel_width))

        if "grabcut" in methods:
            seed = cv2.bitwise_or(color_mask, yolo_mask)
            grabcut_mask = grabcut_from_seed(frame, seed, surface_mask, args.min_area)
            panels.append(label_overlay_panel(frame, grabcut_mask, COLORS["grabcut"], "OpenCV GrabCut", args.panel_width))

        if "yoloe" in methods:
            yoloe_mask = predict_yoloe_mask(yoloe, frame, args)
            yoloe_mask = cv2.bitwise_and(yoloe_mask, surface_mask)
            yoloe_mask = postprocess_mask(yoloe_mask, args.min_area, args.merge_close, fill_holes=False)
            panels.append(label_overlay_panel(frame, yoloe_mask, COLORS["yoloe"], "YOLOE open-vocab", args.panel_width))

        if "gdino-grabcut" in methods:
            boxes = predict_gdino_boxes(gdino_bundle, frame, args)
            gdino_seed = mask_from_boxes(frame.shape[:2], boxes)
            gdino_mask = grabcut_from_seed(frame, gdino_seed, surface_mask, args.min_area)
            panels.append(label_overlay_panel(frame, gdino_mask, COLORS["gdino_grabcut"], "GroundingDINO + GrabCut", args.panel_width))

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


def color_candidate(frame, surface_mask, args) -> np.ndarray:
    thresholds = (args.h_min, args.h_max, args.s_min, args.s_max, args.v_min, args.v_max)
    mask = threshold_muddy(frame, surface_mask, thresholds)
    mask = cleanup_mask(mask, min_area=args.min_area, open_kernel=args.color_open, close_kernel=args.color_close)
    return postprocess_mask(mask, args.min_area, args.merge_close, fill_holes=False)


def grabcut_from_seed(frame: np.ndarray, seed_mask: np.ndarray, surface_mask: np.ndarray, min_area: int) -> np.ndarray:
    if cv2.countNonZero(seed_mask) < min_area:
        return np.zeros(frame.shape[:2], dtype=np.uint8)
    sure_fg = cv2.erode(seed_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(5)))
    probable_fg = cv2.dilate(seed_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(15)))
    probable_fg = cv2.bitwise_and(probable_fg, surface_mask)
    gc_mask = np.full(frame.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[surface_mask == 0] = cv2.GC_BGD
    gc_mask[probable_fg > 0] = cv2.GC_PR_FGD
    gc_mask[sure_fg > 0] = cv2.GC_FGD
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(frame, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros(frame.shape[:2], dtype=np.uint8)
    result = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    result = cv2.bitwise_and(result, surface_mask)
    return postprocess_mask(result, min_area, close_kernel=7, fill_holes=False)


def load_yoloe(args):
    try:
        from ultralytics import YOLOE
    except Exception as exc:  # noqa: BLE001
        print(f"YOLOE unavailable: {exc}", file=sys.stderr)
        return None
    model = YOLOE(args.yoloe_model)
    prompts = [p.strip() for p in args.yoloe_prompts.split(",") if p.strip()]
    model.set_classes(prompts, model.get_text_pe(prompts))
    return model


def predict_yoloe_mask(model, frame, args) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if model is None:
        return mask
    result = model.predict(frame, conf=args.yoloe_conf, imgsz=args.yolo_imgsz, verbose=False)[0]
    if result.masks is None:
        return mask
    height, width = frame.shape[:2]
    for polygon in result.masks.xy:
        points = np.asarray(polygon, dtype=np.int32)
        if len(points) >= 3:
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)
            cv2.fillPoly(mask, [points], 255)
    return mask


def load_gdino(args):
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except Exception as exc:  # noqa: BLE001
        print(f"GroundingDINO unavailable: {exc}", file=sys.stderr)
        return None
    processor = AutoProcessor.from_pretrained(args.gdino_model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino_model)
    model.eval()
    return processor, model


def predict_gdino_boxes(bundle, frame, args) -> np.ndarray:
    if bundle is None:
        return np.empty((0, 4), dtype=np.float32)
    import torch
    from PIL import Image

    processor, model = bundle
    height, width = frame.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil, text=args.gdino_text.lower(), return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    try:
        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=args.gdino_box_thr,
            text_threshold=args.gdino_text_thr,
            target_sizes=[(height, width)],
        )[0]
    except TypeError:
        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=args.gdino_box_thr,
            text_threshold=args.gdino_text_thr,
            target_sizes=[(height, width)],
        )[0]
    return result["boxes"].detach().cpu().numpy() if len(result["boxes"]) else np.empty((0, 4), dtype=np.float32)


def mask_from_boxes(shape: tuple[int, int], boxes: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    height, width = shape
    for x1, y1, x2, y2 in boxes.astype(int):
        x1 = int(np.clip(x1, 0, width - 1))
        x2 = int(np.clip(x2, 0, width - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        y2 = int(np.clip(y2, 0, height - 1))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255
    return mask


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
        result = cv2.vconcat([result, sep, row])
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
