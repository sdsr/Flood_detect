from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "tools" / "render_yolo_plus_methods.py"
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render front, middle, and back calm-stability samples for a folder of videos."
    )
    parser.add_argument("--source-dir", required=True)
    parser.add_argument(
        "--output-dir",
        default="outputs/test_videos_calm07_segments",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-sec", type=float, default=60.0)
    parser.add_argument("--target-fps", type=float, default=15.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--yolo-every", type=int, default=3)
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def probe_video(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Failed to open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    duration = frames / fps if fps > 0 else 0.0
    return {
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration_sec": duration,
    }


def sample_ranges(duration: float, sample_sec: float) -> list[tuple[str, float, float]]:
    if duration <= sample_sec + 0.25:
        return [("full", 0.0, max(0.01, duration))]
    sample_sec = min(sample_sec, duration)
    return [
        ("front", 0.0, sample_sec),
        ("middle", max(0.0, duration * 0.5 - sample_sec * 0.5), sample_sec),
        ("back", max(0.0, duration - sample_sec), sample_sec),
    ]


def safe_directory_name(index: int, path: Path) -> str:
    safe = "".join(
        char if char.isalnum() or char in {"-", "_", ".", "(", ")"} else "_"
        for char in path.stem
    ).strip("._")
    return f"{index:02d}_{safe or 'video'}"


def scaled_odd(value: float, minimum: int = 3) -> int:
    rounded = max(minimum, int(round(value)))
    return rounded if rounded % 2 == 1 else rounded + 1


def write_batch_manifest(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    args = build_parser().parse_args()
    source_dir = Path(args.source_dir).resolve()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model = Path(args.model).resolve()
    if not source_dir.is_dir():
        raise SystemExit(f"Source directory not found: {source_dir}")
    if not model.is_file():
        raise SystemExit(f"Model not found: {model}")

    videos = sorted(
        path
        for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    if not videos:
        raise SystemExit(f"No supported videos found in: {source_dir}")
    if args.max_videos > 0:
        videos = videos[: args.max_videos]

    batch_manifest_path = output_dir / "batch_manifest.json"
    batch = {
        "source_dir": str(source_dir),
        "model": str(model),
        "sample_sec": args.sample_sec,
        "target_fps": args.target_fps,
        "imgsz": args.imgsz,
        "yolo_every": args.yolo_every,
        "status": "running",
        "videos": [],
    }
    write_batch_manifest(batch_manifest_path, batch)

    failures = 0
    for video_index, source in enumerate(videos, start=1):
        info = probe_video(source)
        video_output = output_dir / safe_directory_name(video_index, source)
        video_entry = {"source": str(source), "probe": info, "segments": []}
        batch["videos"].append(video_entry)

        stride = max(1, int(round(info["fps"] / max(1.0, args.target_fps))))
        resolution_ratio = (info["width"] * info["height"]) / (1920.0 * 1080.0)
        min_area = max(400, int(round(4800 * resolution_ratio)))
        close_kernel = scaled_odd(21 * info["height"] / 1080.0, minimum=5)

        for label, start_sec, duration_sec in sample_ranges(
            info["duration_sec"], args.sample_sec
        ):
            segment_output = video_output / label
            segment_manifest = segment_output / "manifest.json"
            expected_video = segment_output / f"07_yolo_calm_temporal_stability_{label}.mp4"
            segment_entry = {
                "label": label,
                "start_sec": round(start_sec, 3),
                "duration_sec": round(duration_sec, 3),
                "output_dir": str(segment_output),
                "status": "pending",
            }
            video_entry["segments"].append(segment_entry)
            write_batch_manifest(batch_manifest_path, batch)

            if (
                not args.overwrite
                and segment_manifest.exists()
                and expected_video.exists()
            ):
                segment_entry["status"] = "skipped_existing"
                segment_entry["output"] = str(expected_video)
                write_batch_manifest(batch_manifest_path, batch)
                continue

            segment_output.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                str(RENDERER),
                "--source",
                str(source),
                "--model",
                str(model),
                "--output-dir",
                str(segment_output),
                "--output-tag",
                label,
                "--start-ms",
                str(start_sec * 1000.0),
                "--duration-sec",
                str(duration_sec),
                "--frame-stride",
                str(stride),
                "--yolo-every",
                str(max(1, args.yolo_every)),
                "--frame-scale",
                "1.0",
                "--imgsz",
                str(args.imgsz),
                "--device",
                args.device,
                "--conf-low",
                "0.16",
                "--conf",
                "0.25",
                "--min-area",
                str(min_area),
                "--mask-alpha",
                "0.40",
                "--variants",
                "07",
                "--calm-rise-alpha",
                "0.12",
                "--calm-fall-alpha",
                "0.04",
                "--calm-on-threshold",
                "0.58",
                "--calm-off-threshold",
                "0.18",
                "--calm-close-kernel",
                str(close_kernel),
                "--calm-soft-floor",
                "0.45",
            ]
            segment_entry["status"] = "running"
            segment_entry["stride"] = stride
            segment_entry["imgsz"] = args.imgsz
            segment_entry["yolo_every"] = max(1, args.yolo_every)
            segment_entry["min_area"] = min_area
            segment_entry["close_kernel"] = close_kernel
            write_batch_manifest(batch_manifest_path, batch)
            print(
                f"START video={video_index}/{len(videos)} segment={label} "
                f"start={start_sec:.1f}s duration={duration_sec:.1f}s",
                flush=True,
            )
            result = subprocess.run(command, cwd=ROOT, check=False)
            if result.returncode == 0 and segment_manifest.exists():
                segment_entry["status"] = "complete"
                segment_entry["output"] = str(expected_video)
                print(
                    f"DONE video={video_index}/{len(videos)} segment={label}",
                    flush=True,
                )
            else:
                failures += 1
                segment_entry["status"] = "failed"
                segment_entry["returncode"] = result.returncode
                print(
                    f"FAILED video={video_index}/{len(videos)} segment={label} "
                    f"returncode={result.returncode}",
                    flush=True,
                )
            write_batch_manifest(batch_manifest_path, batch)

    batch["status"] = "complete" if failures == 0 else "complete_with_failures"
    batch["failures"] = failures
    write_batch_manifest(batch_manifest_path, batch)
    print(f"BATCH_DONE failures={failures} manifest={batch_manifest_path}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
