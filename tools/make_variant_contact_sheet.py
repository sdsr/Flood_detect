from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a contact sheet from rendered comparison videos.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--time-sec", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--cols", type=int, default=2)
    return parser


def read_frame(path: Path, time_sec: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_sec) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def label_panel(frame: np.ndarray, label: str, width: int) -> np.ndarray:
    height = max(1, int(round(frame.shape[0] * width / frame.shape[1])))
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    panel = cv2.copyMakeBorder(resized, 42, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 18, 18))
    cv2.putText(
        panel,
        label,
        (10, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.67,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return panel


def main() -> int:
    args = build_parser().parse_args()
    input_dir = Path(args.input_dir)
    videos = sorted(input_dir.rglob("*.mp4") if args.recursive else input_dir.glob("*.mp4"))
    if not videos:
        raise SystemExit(f"No MP4 files found: {input_dir}")
    panels = []
    for path in videos:
        frame = read_frame(path, args.time_sec)
        if frame is None:
            continue
        label = str(path.relative_to(input_dir).parent).replace("\\", " / ")
        panels.append(label_panel(frame, label, args.width))
    if not panels:
        raise SystemExit("No video frames could be read")
    max_height = max(panel.shape[0] for panel in panels)
    panels = [
        cv2.copyMakeBorder(
            panel,
            0,
            max_height - panel.shape[0],
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(18, 18, 18),
        )
        for panel in panels
    ]
    cols = max(1, args.cols)
    blank = np.zeros_like(panels[0])
    while len(panels) % cols:
        panels.append(blank.copy())
    rows = [cv2.hconcat(panels[index : index + cols]) for index in range(0, len(panels), cols)]
    sheet = cv2.vconcat(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet):
        raise SystemExit(f"Failed to write contact sheet: {output}")
    print(f"saved: {output.resolve()} shape={sheet.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
