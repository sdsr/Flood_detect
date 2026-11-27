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


COLOR = (0, 180, 255)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render optical-flow temporal propagation samples from one YOLO polygon seed label."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--seed-label", required=True)
    parser.add_argument("--output-dir", default="outputs/research/temporal_propagation_samples")
    parser.add_argument("--seed-ms", type=float, required=True)
    parser.add_argument("--before-sec", type=float, default=10.0)
    parser.add_argument("--after-sec", type=float, default=10.0)
    parser.add_argument("--step-sec", type=float, default=2.0)
    parser.add_argument("--frame-scale", type=float, default=0.5)
    parser.add_argument("--panel-width", type=int, default=560)
    parser.add_argument("--surface-preset", default="none")
    parser.add_argument("--surface-polygon", default=None)
    parser.add_argument("--forbid-polygon", default=None)
    parser.add_argument("--min-area", type=int, default=450)
    parser.add_argument("--close-kernel", type=int, default=9)
    parser.add_argument("--fill-holes", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    seed_frame = read_frame(args.source, args.seed_ms)
    if seed_frame is None:
        raise SystemExit(f"failed to read seed frame at {args.seed_ms} ms")

    seed_mask = load_yolo_polygon_mask(args.seed_label, seed_frame.shape[:2])
    if cv2.countNonZero(seed_mask) == 0:
        raise SystemExit(f"seed label produced an empty mask: {args.seed_label}")

    valid_polygons = merge_polygons(
        surface_preset_polygons(args.surface_preset),
        parse_polygons(args.surface_polygon),
    )
    forbid_polygons = parse_polygons(args.forbid_polygon)
    surface_mask = build_surface_mask(seed_frame.shape[:2], valid_polygons, forbid_polygons)
    seed_mask = cv2.bitwise_and(seed_mask, surface_mask)
    seed_mask = postprocess_mask(seed_mask, args.min_area, args.close_kernel, fill_holes=args.fill_holes)

    times = build_times(args.seed_ms, args.before_sec, args.after_sec, args.step_sec)
    frames = {time_ms: read_frame(args.source, time_ms) for time_ms in times}
    frames = {time_ms: frame for time_ms, frame in frames.items() if frame is not None}
    if args.seed_ms not in frames:
        frames[args.seed_ms] = seed_frame

    propagated = {args.seed_ms: seed_mask}
    propagate_direction(
        sorted(time for time in frames if time >= args.seed_ms),
        frames,
        propagated,
        surface_mask,
        args,
    )
    propagate_direction(
        sorted((time for time in frames if time <= args.seed_ms), reverse=True),
        frames,
        propagated,
        surface_mask,
        args,
    )

    rows = []
    for index, time_ms in enumerate(sorted(frames)):
        frame = frames[time_ms]
        mask = propagated.get(time_ms, np.zeros(frame.shape[:2], dtype=np.uint8))
        title = f"seed t={format_ms(time_ms)}" if time_ms == args.seed_ms else f"flow-propagated t={format_ms(time_ms)}"
        row = concat_panels(
            [
                label_panel(frame, f"original t={format_ms(time_ms)}", args.panel_width),
                label_overlay_panel(frame, mask, title, args.panel_width),
            ]
        )
        rows.append(row)
        out_path = image_dir / f"sample_{index:03d}_{int(time_ms):08d}ms.jpg"
        cv2.imwrite(str(out_path), row)
        print(f"saved row: {out_path}", flush=True)

    sheet = concat_rows(rows)
    sheet_path = out_dir / "contact_sheet.jpg"
    cv2.imwrite(str(sheet_path), sheet)
    print(f"saved contact sheet: {sheet_path.resolve()}", flush=True)
    return 0


def propagate_direction(times: list[float], frames: dict[float, np.ndarray], masks: dict[float, np.ndarray], surface_mask, args) -> None:
    if len(times) < 2:
        return
    previous_time = times[0]
    for current_time in times[1:]:
        previous_frame = frames[previous_time]
        current_frame = frames[current_time]
        previous_mask = masks[previous_time]
        current_mask = warp_mask(previous_frame, current_frame, previous_mask)
        current_mask = cv2.bitwise_and(current_mask, surface_mask)
        current_mask = postprocess_mask(current_mask, args.min_area, args.close_kernel, fill_holes=args.fill_holes)
        masks[current_time] = current_mask
        previous_time = current_time


def warp_mask(source_frame: np.ndarray, target_frame: np.ndarray, source_mask: np.ndarray) -> np.ndarray:
    source_gray = cv2.cvtColor(source_frame, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(target_frame, cv2.COLOR_BGR2GRAY)
    # Flow is target->source, so remapping source_mask with grid+flow estimates target coordinates.
    flow = cv2.calcOpticalFlowFarneback(
        target_gray,
        source_gray,
        None,
        pyr_scale=0.5,
        levels=4,
        winsize=31,
        iterations=4,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    )
    height, width = target_gray.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    warped = cv2.remap(
        source_mask,
        grid_x + flow[:, :, 0],
        grid_y + flow[:, :, 1],
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.where(warped > 127, 255, 0).astype(np.uint8)


def load_yolo_polygon_mask(label_path: str, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    mask = np.zeros(shape, dtype=np.uint8)
    path = Path(label_path)
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        coords = [float(value) for value in parts[1:]]
        points = []
        for x, y in zip(coords[0::2], coords[1::2]):
            points.append((int(round(x * width)), int(round(y * height))))
        if len(points) >= 3:
            cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 255)
    return mask


def read_frame(source: str, time_ms: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"failed to open source: {source}")
    frame = None
    for offset in (0, 100, 250, 500, 1000):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_ms + offset))
        ok, candidate = cap.read()
        if ok:
            frame = candidate
            break
    cap.release()
    return frame


def build_times(seed_ms: float, before_sec: float, after_sec: float, step_sec: float) -> list[float]:
    step_ms = max(1.0, step_sec * 1000.0)
    start = max(0.0, seed_ms - before_sec * 1000.0)
    end = max(seed_ms, seed_ms + after_sec * 1000.0)
    times = []
    current = start
    while current <= end + 1:
        times.append(round(current, 3))
        current += step_ms
    if seed_ms not in times:
        times.append(seed_ms)
    return sorted(set(times))


def merge_polygons(*items):
    merged = []
    for item in items:
        if item:
            merged.extend(item)
    return tuple(merged)


def label_overlay_panel(frame: np.ndarray, mask: np.ndarray, title: str, panel_width: int) -> np.ndarray:
    image = frame.copy()
    area = int(cv2.countNonZero(mask))
    if area > 0:
        overlay = image.copy()
        overlay[mask > 0] = COLOR
        cv2.addWeighted(overlay, 0.34, image, 0.66, 0, image)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, COLOR, 2, cv2.LINE_AA)
    return label_panel(image, f"{title} area={area}", panel_width, COLOR)


def label_panel(image: np.ndarray, title: str, panel_width: int, color=(255, 255, 255)) -> np.ndarray:
    resized = resize_to_width(image, panel_width)
    panel = cv2.copyMakeBorder(resized, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(panel, title[:90], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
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
