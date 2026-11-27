"""Render a real CCTV source with the newly fine-tuned flood segmenter.

The output is a side-by-side H.264 MP4 (source | FDMS mask overlay) plus a
contact sheet and a JSON manifest.  It deliberately reuses the production
FDMS class-0, uncropped-mask adapter and temporal overlay implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = WORKSPACE / "outputs" / "flood_model_video" / "source_vs_overlay.mp4"

# Camera-specific ROI from pohang_rain_20250908_154519_02.avi. It must be
# explicitly selected; applying it to another camera can hide valid detections.
POHANG_ROAD_ROI = (
    (0.0, 0.535),
    (1.0, 0.170),
    (1.0, 1.0),
    (0.0, 1.0),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def parse_roi(value: str) -> tuple[tuple[float, float], ...]:
    try:
        points = json.loads(value)
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError("at least three vertices are required")
        if any(not isinstance(p, list) or len(p) != 2 for p in points):
            raise ValueError("each vertex must be [x, y]")
        roi = tuple((float(x), float(y)) for x, y in points)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for p in roi for v in p):
            raise ValueError("coordinates must be finite and between 0 and 1")
        area = sum(x * roi[(i + 1) % len(roi)][1] - y * roi[(i + 1) % len(roi)][0]
                   for i, (x, y) in enumerate(roi))
        if abs(area) < 1e-10:
            raise ValueError("ROI must have nonzero area")
        return roi
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(f"invalid normalized ROI: {exc}") from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render source | flood mask using the external FDMS CPU profile.",
        epilog="Use the Python/runtime versions required by the selected FDMS backend. "
               "--check-only performs the same model preflight and warmup without writing a video.",
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True, help="Trusted model SHA256; checked before loading")
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--fdms-root", type=Path, help="FDMS checkout root containing flood_traffic_ems/backend")
    backend.add_argument("--backend-root", type=Path, help="Directory containing app/ai/model.py and flood_seg_overlay.py")
    parser.add_argument("--ultralytics-target", type=Path, help="Optional pinned package directory; otherwise use the active environment")
    parser.add_argument("--ffmpeg", type=Path, help="FFmpeg executable; otherwise use installed imageio-ffmpeg")
    roi = parser.add_mutually_exclusive_group(required=True)
    roi.add_argument("--roi", type=parse_roi, help="Normalized polygon as JSON, e.g. [[0,0.5],[1,0.5],[1,1],[0,1]]")
    roi.add_argument("--roi-preset", choices=("pohang-road", "full-frame"), help="pohang-road is only for the original Pohang rain CCTV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--inference-fps", type=float, default=5.0)
    parser.add_argument("--title", default="FINE-TUNED FLOOD MASK", help="ASCII overlay caption (OpenCV font)")
    parser.add_argument("--best-epoch", type=int, help="Optional checkpoint epoch, recorded in the manifest")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing output artifacts")
    args = parser.parse_args(argv)
    args.expected_sha256 = args.expected_sha256.strip().upper()
    if re.fullmatch(r"[0-9A-F]{64}", args.expected_sha256) is None:
        parser.error("--expected-sha256 must contain 64 hexadecimal characters")
    if args.imgsz < 32 or not 0.01 <= args.confidence <= 0.99:
        parser.error("--imgsz must be >= 32; --confidence must be between 0.01 and 0.99")
    if not math.isfinite(args.inference_fps) or args.inference_fps <= 0:
        parser.error("--inference-fps must be positive and finite")
    if args.best_epoch is not None and args.best_epoch < 1:
        parser.error("--best-epoch must be positive")
    if not args.title.isascii():
        parser.error("--title must use ASCII text supported by the OpenCV font")
    if args.roi_preset == "pohang-road":
        args.roi = POHANG_ROAD_ROI
    elif args.roi_preset == "full-frame":
        args.roi = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    return args


def resolve_runtime_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    """Validate local inputs and integrity before importing an external backend."""
    source = args.source.resolve(strict=True)
    model_path = args.model.resolve(strict=True)
    if not source.is_file() or not model_path.is_file():
        raise ValueError("--source and --model must be files")
    digest = sha256_file(model_path)
    if digest != args.expected_sha256:
        raise ValueError(f"model SHA256 mismatch: expected {args.expected_sha256}, found {digest}")
    backend = args.backend_root or (args.fdms_root / "flood_traffic_ems" / "backend")
    backend = backend.resolve(strict=True)
    for module in ("model.py", "flood_seg_overlay.py"):
        if not (backend / "app" / "ai" / module).is_file():
            raise ValueError(f"FDMS backend is missing app/ai/{module}: {backend}")
    if args.ultralytics_target is not None:
        args.ultralytics_target = args.ultralytics_target.resolve(strict=True)
        if not (args.ultralytics_target / "ultralytics" / "__init__.py").is_file():
            raise ValueError("--ultralytics-target must contain the ultralytics package")
    if args.ffmpeg is None:
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError("install imageio-ffmpeg or pass --ffmpeg /path/to/executable") from exc
        ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve(strict=True)
    else:
        ffmpeg = args.ffmpeg.resolve(strict=True)
    if not ffmpeg.is_file():
        raise ValueError("FFmpeg executable must be a file")
    output = args.output.resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("--output must use the .mp4 extension")
    if output in (source, model_path):
        raise ValueError("--output must not overwrite the source video or model")
    artifacts = (output, output.with_suffix(".manifest.json"), output.with_suffix(".ffmpeg.log"),
                 output.with_name(output.stem + "_contact_sheet.jpg"))
    if not args.check_only and not args.overwrite and any(p.exists() for p in artifacts):
        raise FileExistsError("output artifacts already exist; choose a new output or use --overwrite")
    return source, model_path, backend, ffmpeg


class H264Writer:
    def __init__(self, path: Path, width: int, height: int, fps: float, ffmpeg: Path) -> None:
        self.path = path
        self.log_path = path.with_suffix(".ffmpeg.log")
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        command = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
            "-an",
            "-sn",
            "-dn",
            "-c:v",
            "libx264",
            "-profile:v",
            "main",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-movflags",
            "+faststart",
            str(path),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self.log_handle,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def write(self, frame) -> None:
        import numpy as np

        if self.process.stdin is None:
            raise RuntimeError("FFmpeg stdin is unavailable")
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        return_code = self.process.wait(timeout=180)
        self.log_handle.close()
        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg exited with {return_code}; inspect {self.log_path}"
            )

    def abort(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=30)
        self.log_handle.close()


def add_label(frame, text: str):
    import cv2

    output = frame.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 48), (0, 0, 0), -1)
    cv2.putText(
        output,
        text,
        (16, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return output


def main() -> int:
    args = parse_args()
    source, model_path, backend, ffmpeg = resolve_runtime_paths(args)
    output = args.output.resolve()

    import_paths = [str(backend)]
    if args.ultralytics_target is not None:
        import_paths.insert(0, str(args.ultralytics_target))
    sys.path[:0] = import_paths
    import cv2
    import numpy as np

    from app.ai.flood_seg_overlay import (
        FloodSegOverlayOptions,
        FloodSegOverlaySession,
    )
    from app.ai.model import FloodSegModelConfig, preflight_and_load_model

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open source: {source}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    source_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    capture.release()
    if min(width, height, fps, source_frames) <= 0:
        raise RuntimeError("invalid video metadata")

    config = FloodSegModelConfig.cpu(
        model_path,
        expected_sha256=args.expected_sha256,
        imgsz=args.imgsz,
        confidence=args.confidence,
    )
    predictor = preflight_and_load_model(config, ffmpeg_executable=ffmpeg)
    if args.check_only:
        print(f"preflight passed: {width}x{height}, {source_frames} frames at {fps:.6f}fps")
        print(f"verified model: {model_path} ({args.expected_sha256})")
        print(f"backend: {backend}; device: {config.device}; ffmpeg: {ffmpeg}")
        print("model loaded and warmed up; no output artifacts written")
        return 0
    options = FloodSegOverlayOptions(
        inference_fps=args.inference_fps,
        mask_alpha=0.40,
        color=(255, 255, 0),
        min_area=4800,
        close_kernel=0,
        fill_holes=False,
        edge_snap_pixels=0,
        edge_snap_left_pixels=0,
        edge_snap_right_pixels=0,
        use_channel_roi=True,
    )
    session = FloodSegOverlaySession(
        predictor,
        options,
        clip_id=output.stem,
        roi=args.roi,
    )

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"cannot reopen source: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    panel_width, panel_height = 960, 540
    try:
        writer = H264Writer(output, panel_width * 2, panel_height, fps, ffmpeg)
    except BaseException:
        capture.release()
        raise
    selected_frames: list[np.ndarray] = []
    # Sample the whole clip rather than only its first minute.  This keeps the
    # contact sheet representative for both the 60-second preview and longer
    # source videos.
    selected_indices = {
        max(0, min(source_frames - 1, int(round(fraction * (source_frames - 1)))))
        for fraction in (0.10, 0.35, 0.65, 0.90)
    }
    confidence_samples: list[float] = []
    area_samples: list[float] = []
    frame_index = 0
    previous_inference_count = 0
    started = time.monotonic()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rendered = session.render(frame, fps)
            if session.inference_count != previous_inference_count:
                previous_inference_count = session.inference_count
                confidence_samples.append(float(session.last_confidence))
                area_samples.append(
                    float(np.count_nonzero(session.cached_mask)) / (width * height)
                )
                if previous_inference_count == 1 or previous_inference_count % 25 == 0:
                    print(
                        f"inference {previous_inference_count}: "
                        f"frame={frame_index}, conf={session.last_confidence:.3f}, "
                        f"area={area_samples[-1]:.4f}",
                        flush=True,
                    )

            left = cv2.resize(frame, (panel_width, panel_height), cv2.INTER_AREA)
            right = cv2.resize(rendered, (panel_width, panel_height), cv2.INTER_AREA)
            left = add_label(left, "SOURCE CCTV")
            right = add_label(right, args.title)
            panel = np.hstack((left, right))
            writer.write(panel)
            if frame_index in selected_indices:
                selected_frames.append(panel.copy())
            frame_index += 1
    except BaseException:
        writer.abort()
        raise
    finally:
        capture.release()
    writer.close()

    if frame_index != source_frames:
        raise RuntimeError(f"decoded {frame_index} frames, expected {source_frames}")

    contact_sheet = output.with_name(output.stem + "_contact_sheet.jpg")
    if selected_frames:
        cells = [cv2.resize(frame, (960, 270), cv2.INTER_AREA) for frame in selected_frames]
        while len(cells) % 2:
            cells.append(np.zeros_like(cells[-1]))
        rows = [np.hstack(cells[index : index + 2]) for index in range(0, len(cells), 2)]
        sheet = np.vstack(rows)
        if not cv2.imwrite(str(contact_sheet), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"cannot write contact sheet: {contact_sheet}")

    check = cv2.VideoCapture(str(output))
    output_frames = int(round(check.get(cv2.CAP_PROP_FRAME_COUNT)))
    output_fps = float(check.get(cv2.CAP_PROP_FPS))
    check.release()
    if output_frames != source_frames or abs(output_fps - fps) > 0.01:
        raise RuntimeError(
            f"output verification failed: {output_frames} frames at {output_fps} fps"
        )

    elapsed = time.monotonic() - started
    manifest = {
        "source": str(source),
        "sourceSha256": sha256_file(source),
        "model": str(model_path),
        "modelSha256": sha256_file(model_path),
        "modelExpectedSha256": args.expected_sha256.upper(),
        "modelBestEpoch": args.best_epoch,
        "backendRoot": str(backend),
        "ffmpegExecutable": str(ffmpeg),
        "ultralyticsTarget": str(args.ultralytics_target) if args.ultralytics_target else None,
        "output": str(output),
        "outputSha256": sha256_file(output),
        "contactSheet": str(contact_sheet),
        "video": {
            "width": width,
            "height": height,
            "fps": fps,
            "frames": frame_index,
            "seconds": frame_index / fps,
        },
        "inference": {
            "device": config.device,
            "imgsz": args.imgsz,
            "confidenceThreshold": args.confidence,
            "inferenceFps": args.inference_fps,
            "effectiveInferenceFps": fps / max(1, int(round(fps / args.inference_fps))),
            "count": session.inference_count,
            "meanConfidence": float(np.mean(confidence_samples)),
            "minimumConfidence": float(np.min(confidence_samples)),
            "maximumConfidence": float(np.max(confidence_samples)),
            "meanPreparedMaskAreaFraction": float(np.mean(area_samples)),
            "nonemptyPreparedMasks": int(sum(value > 0 for value in area_samples)),
        },
        "overlay": {
            "roi": args.roi,
            "roiPreset": args.roi_preset,
            "title": args.title,
            "alpha": options.mask_alpha,
            "colorBgr": options.color,
            "temporalFilter": True,
            "inventedGeometry": False,
        },
        "elapsedSeconds": round(elapsed, 3),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"saved: {output}", flush=True)
    print(f"contact sheet: {contact_sheet}", flush=True)
    print(f"manifest: {manifest_path}", flush=True)
    print(f"elapsed: {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
