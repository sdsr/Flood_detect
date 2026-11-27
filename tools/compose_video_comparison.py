from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compose two synchronized videos side by side.")
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--left-label", default="LEFT")
    parser.add_argument("--right-label", default="RIGHT")
    parser.add_argument("--label-height", type=int, default=38)
    return parser


def add_label(frame: np.ndarray, label: str, height: int) -> np.ndarray:
    canvas = cv2.copyMakeBorder(
        frame,
        max(0, height),
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(18, 18, 18),
    )
    cv2.putText(
        canvas,
        label,
        (12, max(25, height - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return canvas


def main() -> int:
    args = build_parser().parse_args()
    left = cv2.VideoCapture(args.left)
    right = cv2.VideoCapture(args.right)
    if not left.isOpened() or not right.isOpened():
        raise SystemExit("failed to open one or both input videos")

    left_fps = left.get(cv2.CAP_PROP_FPS) or 30.0
    right_fps = right.get(cv2.CAP_PROP_FPS) or left_fps
    fps = min(left_fps, right_fps)
    width = int(left.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(left.get(cv2.CAP_PROP_FRAME_HEIGHT))
    label_height = max(0, args.label_height)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width * 2, height + label_height),
    )
    if not writer.isOpened():
        raise SystemExit(f"failed to create output video: {output}")

    written = 0
    while True:
        ok_left, frame_left = left.read()
        ok_right, frame_right = right.read()
        if not ok_left or not ok_right:
            break
        if frame_right.shape[:2] != (height, width):
            frame_right = cv2.resize(frame_right, (width, height), interpolation=cv2.INTER_AREA)
        panel_left = add_label(frame_left, args.left_label, label_height)
        panel_right = add_label(frame_right, args.right_label, label_height)
        writer.write(cv2.hconcat([panel_left, panel_right]))
        written += 1

    writer.release()
    left.release()
    right.release()
    print(f"saved: {output.resolve()}")
    print(f"frames={written}, fps={fps:.3f}, duration={written / fps:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
