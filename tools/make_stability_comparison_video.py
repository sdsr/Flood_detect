from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Place baseline, legacy stability, and calm stability videos side by side."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--panel-width", type=int, default=640)
    parser.add_argument("--panel-height", type=int, default=360)
    return parser


def find_one(directory: Path, prefix: str) -> Path:
    matches = sorted(directory.glob(f"{prefix}*.mp4"))
    if not matches:
        raise FileNotFoundError(f"No video matching {prefix}*.mp4 in {directory}")
    return matches[0]


def main() -> int:
    args = build_parser().parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        find_one(input_dir, "00_yolo_baseline_"),
        find_one(input_dir, "01_yolo_region_hysteresis_ema_"),
        find_one(input_dir, "07_yolo_calm_temporal_stability_"),
    ]
    captures = [cv2.VideoCapture(str(path)) for path in paths]
    if not all(capture.isOpened() for capture in captures):
        for capture in captures:
            capture.release()
        raise RuntimeError("Failed to open one or more comparison videos")

    fps_values = [capture.get(cv2.CAP_PROP_FPS) for capture in captures]
    fps = min(value for value in fps_values if value > 0)
    frame_counts = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
    frame_limit = min(frame_counts)
    panel_size = (max(1, args.panel_width), max(1, args.panel_height))
    output_size = (panel_size[0] * len(captures), panel_size[1])
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        output_size,
    )
    if not writer.isOpened():
        for capture in captures:
            capture.release()
        raise RuntimeError(f"Failed to open output writer: {output_path}")

    written = 0
    try:
        for _index in range(frame_limit):
            frames = []
            for capture in captures:
                ok, frame = capture.read()
                if not ok:
                    frames = []
                    break
                frames.append(cv2.resize(frame, panel_size, interpolation=cv2.INTER_AREA))
            if not frames:
                break
            writer.write(np.hstack(frames))
            written += 1
    finally:
        writer.release()
        for capture in captures:
            capture.release()

    print(
        f"saved: {output_path} frames={written} fps={fps:.3f} "
        f"seconds={written / fps:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
