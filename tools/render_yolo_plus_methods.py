from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.flood_mask_variants import (  # noqa: E402
    CalmTemporalMaskStabilizer,
    DetectorSeededVOSMemory,
    FloodComponentVerifier,
    FloodNetSegFormer,
    RegionHysteresisFilter,
    ShortFlowFilter,
    cleanup_flood_mask,
    polygon_mask,
)
from src.water_edge_segmenter import surface_preset_polygons  # noqa: E402


VARIANTS = {
    "00": "YOLO26s baseline",
    "01": "YOLO + region hysteresis + EMA",
    "02": "YOLO + camera scene guard",
    "03": "YOLO + short optical flow",
    "04": "YOLO + FloodNet SegFormer",
    "05": "YOLO + VOS-style keyframe memory",
    "06": "YOLO + hard-negative verifier",
    "07": "YOLO + calm temporal stability",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render one shared YOLO inference stream into selected comparison videos."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--output-tag",
        default="5min",
        help="Filename suffix such as 30s, 1min, or 5min.",
    )
    parser.add_argument("--start-ms", type=float, default=1_050_000.0)
    parser.add_argument("--duration-sec", type=float, default=300.0)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument(
        "--yolo-every",
        type=int,
        default=1,
        help="Run YOLO every N output frames and reuse the latest mask between inferences.",
    )
    parser.add_argument("--frame-scale", type=float, default=1.0)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf-low", type=float, default=0.16)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--min-area", type=int, default=4800)
    parser.add_argument("--mask-alpha", type=float, default=0.40)
    parser.add_argument("--water-color", default="255,255,0", help="B,G,R")
    parser.add_argument("--surface-preset", default="yeongildae")
    parser.add_argument(
        "--semantic-model",
        default="rbh227/floodnet-segformer",
    )
    parser.add_argument(
        "--semantic-processor",
        default="nvidia/segformer-b0-finetuned-ade-512-512",
    )
    parser.add_argument("--semantic-threshold", type=float, default=0.16)
    parser.add_argument(
        "--semantic-every",
        type=int,
        default=30,
        help="Run SegFormer every N processed frames and reuse its score between runs.",
    )
    parser.add_argument(
        "--verifier-dataset",
        default="datasets/flood_yolo26s_singlecls_empty_aug_neg0_45_20260709",
    )
    parser.add_argument(
        "--verifier-model",
        default="models/flood_seg/flood_component_verifier_rtrees.xml",
    )
    parser.add_argument("--verifier-max-images", type=int, default=320)
    parser.add_argument(
        "--calm-rise-alpha",
        type=float,
        default=0.12,
        help="How quickly new mask pixels accumulate; lower is calmer but slower to appear.",
    )
    parser.add_argument(
        "--calm-fall-alpha",
        type=float,
        default=0.04,
        help="How quickly missing mask pixels decay; lower keeps detections longer.",
    )
    parser.add_argument("--calm-on-threshold", type=float, default=0.58)
    parser.add_argument("--calm-off-threshold", type=float, default=0.18)
    parser.add_argument("--calm-close-kernel", type=int, default=21)
    parser.add_argument("--calm-soft-floor", type=float, default=0.45)
    parser.add_argument("--variants", default="00,01,02,03,04,05,06")
    parser.add_argument("--hide-title", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    return parser


def parse_bgr(value: str) -> tuple[int, int, int]:
    parts = [int(item.strip()) for item in value.split(",")]
    if len(parts) != 3:
        raise ValueError("--water-color must be B,G,R")
    return tuple(int(np.clip(item, 0, 255)) for item in parts)  # type: ignore[return-value]


def predict_yolo_instances(model, frame, args):
    results = model.predict(
        source=frame,
        imgsz=args.imgsz,
        conf=args.conf_low,
        device=args.device,
        verbose=False,
    )
    if not results:
        return [], np.zeros(frame.shape[:2], dtype=np.float32)
    result = results[0]
    if result.masks is None:
        return [], np.zeros(frame.shape[:2], dtype=np.float32)

    confidences = []
    if result.boxes is not None and result.boxes.conf is not None:
        confidences = result.boxes.conf.detach().cpu().numpy().astype(float).tolist()
    raw_masks = result.masks.data.detach().cpu().numpy()
    confidence_map = np.zeros(frame.shape[:2], dtype=np.float32)
    instances: list[tuple[np.ndarray, float]] = []
    for index, raw_mask in enumerate(raw_masks):
        confidence = float(confidences[index]) if index < len(confidences) else 1.0
        resized = cv2.resize(
            raw_mask,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        mask = np.where(resized >= 0.5, 255, 0).astype(np.uint8)
        if cv2.countNonZero(mask) == 0:
            continue
        instances.append((mask, confidence))
        confidence_map[mask > 0] = np.maximum(confidence_map[mask > 0], confidence)
    return instances, confidence_map


def union_instances(instances, threshold: float, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for instance_mask, confidence in instances:
        if confidence >= threshold:
            mask[instance_mask > 0] = 255
    return mask


def overlay_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    *,
    color: tuple[int, int, int],
    alpha: float,
    title: str | None,
) -> np.ndarray:
    output = frame.copy()
    selected = mask > 0
    if np.any(selected):
        color_array = np.asarray(color, dtype=np.float32)
        pixel_alpha = (
            alpha * mask[selected].astype(np.float32) / 255.0
        )[:, np.newaxis]
        output[selected] = (
            output[selected].astype(np.float32) * (1.0 - pixel_alpha)
            + color_array * pixel_alpha
        ).astype(np.uint8)
    if title:
        title_width = min(output.shape[1] - 16, max(420, 18 + len(title) * 15))
        cv2.rectangle(output, (8, 8), (title_width, 46), (0, 0, 0), -1)
        cv2.putText(
            output,
            title,
            (18, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
    return output


def open_writers(
    output_dir: Path,
    variants: list[str],
    fps: float,
    size: tuple[int, int],
    output_tag: str,
):
    writers = {}
    paths = {}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for key in variants:
        slug = {
            "00": "00_yolo_baseline",
            "01": "01_yolo_region_hysteresis_ema",
            "02": "02_yolo_scene_guard",
            "03": "03_yolo_optical_flow",
            "04": "04_yolo_floodnet_segformer",
            "05": "05_yolo_vos_memory_proxy",
            "06": "06_yolo_hard_negative_verifier",
            "07": "07_yolo_calm_temporal_stability",
        }[key]
        safe_tag = "".join(
            char if char.isalnum() or char in {"-", "_"} else "_"
            for char in output_tag.strip()
        )
        path = output_dir / f"{slug}_{safe_tag}.mp4" if safe_tag else output_dir / f"{slug}.mp4"
        writer = cv2.VideoWriter(str(path), fourcc, fps, size)
        if not writer.isOpened():
            for opened_writer in writers.values():
                opened_writer.release()
            raise RuntimeError(f"Failed to open output writer: {path}")
        writers[key] = writer
        paths[key] = path
    return writers, paths


def seek_first_frame(cap: cv2.VideoCapture, start_ms: float):
    for offset in (0, 250, 500, 1000, 2000, 4000):
        target = max(0.0, start_ms + offset)
        cap.set(cv2.CAP_PROP_POS_MSEC, target)
        ok, frame = cap.read()
        if ok:
            actual = cap.get(cv2.CAP_PROP_POS_MSEC)
            return frame, actual if actual > 0 else target
    return None, None


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def update_stability_stats(state: dict, mask: np.ndarray) -> None:
    current = mask > 0
    area_fraction = float(current.mean())
    state["area_sum"] += area_fraction
    state["area_sq_sum"] += area_fraction * area_fraction
    previous = state["previous"]
    previous_soft = state["previous_soft"]
    if previous is not None and previous_soft is not None:
        union = int(np.logical_or(previous, current).sum())
        intersection = int(np.logical_and(previous, current).sum())
        state["iou_sum"] += 1.0 if union == 0 else intersection / union
        state["changed_sum"] += float(np.logical_xor(previous, current).mean())
        state["soft_delta_sum"] += float(
            np.abs(mask.astype(np.int16) - previous_soft.astype(np.int16)).mean()
            / 255.0
        )
        state["transition_count"] += 1
    state["previous"] = current.copy()
    state["previous_soft"] = mask.copy()
    state["frame_count"] += 1


def summarize_stability_stats(state: dict) -> dict[str, float | int]:
    frames = int(state["frame_count"])
    transitions = int(state["transition_count"])
    mean_area = state["area_sum"] / max(1, frames)
    variance = max(0.0, state["area_sq_sum"] / max(1, frames) - mean_area**2)
    return {
        "frames": frames,
        "mean_mask_area_fraction": round(mean_area, 6),
        "mask_area_std_fraction": round(float(np.sqrt(variance)), 6),
        "mean_temporal_iou": round(state["iou_sum"] / max(1, transitions), 6),
        "mean_changed_frame_fraction": round(
            state["changed_sum"] / max(1, transitions), 6
        ),
        "mean_soft_alpha_delta": round(
            state["soft_delta_sum"] / max(1, transitions), 6
        ),
    }


def main() -> int:
    args = build_parser().parse_args()
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    unknown = sorted(set(variants) - set(VARIANTS))
    if unknown:
        raise SystemExit(f"Unknown variants: {unknown}")
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = resolve_path(args.source)
    model_path = resolve_path(args.model)
    if not source_path.exists():
        raise SystemExit(f"Source not found: {source_path}")
    if not model_path.exists():
        raise SystemExit(f"YOLO model not found: {model_path}")

    from ultralytics import YOLO

    print(f"Loading YOLO model: {model_path}", flush=True)
    yolo = YOLO(str(model_path))

    semantic = None
    if "04" in variants:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        print(f"Loading FloodNet SegFormer: {args.semantic_model}", flush=True)
        semantic = FloodNetSegFormer(
            args.semantic_model,
            args.semantic_processor,
            threshold=args.semantic_threshold,
        )

    verifier = None
    verifier_metadata = None
    verifier_path = resolve_path(args.verifier_model)
    if "06" in variants:
        if verifier_path.exists():
            print(f"Loading component verifier: {verifier_path}", flush=True)
            verifier = FloodComponentVerifier.load(verifier_path)
            metadata_path = verifier_path.with_suffix(".json")
            if metadata_path.exists():
                verifier_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            dataset_dir = resolve_path(args.verifier_dataset)
            print(f"Training component verifier from: {dataset_dir}", flush=True)
            verifier, verifier_metadata = FloodComponentVerifier.train_from_dataset(
                dataset_dir,
                verifier_path,
                max_images=args.verifier_max_images,
            )
            print(f"Verifier training: {json.dumps(verifier_metadata, ensure_ascii=False)}", flush=True)

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open source: {source_path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_scale = float(np.clip(args.frame_scale, 0.1, 1.0))
    output_width = max(1, int(round(source_width * frame_scale)))
    output_height = max(1, int(round(source_height * frame_scale)))
    stride = max(1, int(args.frame_stride))
    output_fps = source_fps / stride
    end_ms = args.start_ms + max(0.01, args.duration_sec) * 1000.0

    pending_frame, pending_ms = seek_first_frame(cap, args.start_ms)
    if pending_frame is None:
        cap.release()
        raise SystemExit(f"Failed to seek to {args.start_ms:.0f} ms")

    writers, output_paths = open_writers(
        output_dir,
        variants,
        output_fps,
        (output_width, output_height),
        args.output_tag,
    )
    min_area = max(1, int(round(args.min_area * frame_scale * frame_scale)))
    region_filter = RegionHysteresisFilter(min_area=min_area)
    calm_filter = CalmTemporalMaskStabilizer(
        min_area=min_area,
        rise_alpha=args.calm_rise_alpha,
        fall_alpha=args.calm_fall_alpha,
        on_threshold=args.calm_on_threshold,
        off_threshold=args.calm_off_threshold,
        close_kernel=max(1, int(round(args.calm_close_kernel * frame_scale))),
        soft_floor=args.calm_soft_floor,
    )
    flow_filter = ShortFlowFilter(min_area=min_area)
    vos_filter = DetectorSeededVOSMemory(
        min_area=min_area,
        keyframe_interval=max(1, int(round(output_fps))),
        max_memory_frames=max(1, int(round(output_fps * 2.0))),
    )
    scene_mask = polygon_mask(
        (output_height, output_width),
        surface_preset_polygons(args.surface_preset),
    )

    color = parse_bgr(args.water_color)
    alpha = float(np.clip(args.mask_alpha, 0.0, 1.0))
    semantic_mask = np.zeros((output_height, output_width), dtype=np.uint8)
    semantic_score = np.zeros((output_height, output_width), dtype=np.float32)
    semantic_runs = 0
    stability_stats = {
        key: {
            "previous": None,
            "previous_soft": None,
            "frame_count": 0,
            "transition_count": 0,
            "area_sum": 0.0,
            "area_sq_sum": 0.0,
            "iou_sum": 0.0,
            "changed_sum": 0.0,
            "soft_delta_sum": 0.0,
        }
        for key in variants
    }
    cached_instances = []
    cached_confidence_map = np.zeros((output_height, output_width), dtype=np.float32)
    has_yolo_result = False
    yolo_runs = 0
    read_count = 0
    processed = 0
    started = time.time()
    current_ms = pending_ms if pending_ms is not None else args.start_ms
    print(
        f"Source: {source_width}x{source_height} {source_fps:.3f}fps; "
        f"output={output_width}x{output_height} {output_fps:.3f}fps; "
        f"range={args.start_ms:.0f}-{end_ms:.0f}ms",
        flush=True,
    )

    try:
        while True:
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                current_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if current_ms >= end_ms:
                break
            read_count += 1
            if (read_count - 1) % stride != 0:
                continue
            if frame_scale < 0.999:
                frame = cv2.resize(
                    frame,
                    (output_width, output_height),
                    interpolation=cv2.INTER_AREA,
                )

            yolo_every = max(1, int(args.yolo_every))
            if processed % yolo_every == 0 or not has_yolo_result:
                cached_instances, cached_confidence_map = predict_yolo_instances(yolo, frame, args)
                has_yolo_result = True
                yolo_runs += 1
            instances = cached_instances
            confidence_map = cached_confidence_map
            baseline = union_instances(instances, args.conf, frame.shape[:2])
            baseline = cleanup_flood_mask(baseline, min_area=min_area)
            low_mask = union_instances(instances, args.conf_low, frame.shape[:2])
            low_mask = cleanup_flood_mask(low_mask, min_area=min_area)

            masks: dict[str, np.ndarray] = {"00": baseline}
            if "01" in variants:
                masks["01"] = region_filter.update(low_mask, confidence_map)
            if "02" in variants:
                masks["02"] = cleanup_flood_mask(
                    cv2.bitwise_and(baseline, scene_mask),
                    min_area=min_area,
                )
            if "03" in variants:
                masks["03"] = flow_filter.update(frame, baseline)
            if "04" in variants:
                assert semantic is not None
                if processed % max(1, args.semantic_every) == 0:
                    semantic_mask, semantic_score = semantic.predict(frame)
                    semantic_mask = cleanup_flood_mask(
                        cv2.bitwise_and(semantic_mask, scene_mask),
                        min_area=min_area,
                    )
                    semantic_runs += 1
                proximity_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121))
                near_yolo = cv2.dilate(baseline, proximity_kernel)
                supported = cv2.bitwise_and(semantic_mask, near_yolo)
                strong = np.where(semantic_score >= 0.50, 255, 0).astype(np.uint8)
                strong = cv2.bitwise_and(strong, scene_mask)
                semantic_fused = cv2.bitwise_or(baseline, supported)
                semantic_fused = cv2.bitwise_or(semantic_fused, strong)
                masks["04"] = cleanup_flood_mask(semantic_fused, min_area=min_area)
            if "05" in variants:
                masks["05"] = vos_filter.update(frame, baseline, processed)
            if "06" in variants:
                assert verifier is not None
                masks["06"] = verifier.filter_mask(
                    frame,
                    baseline,
                    confidence_map,
                    min_area=min_area,
                )
            if "07" in variants:
                masks["07"] = calm_filter.update(baseline)

            for key in variants:
                title = None if args.hide_title else VARIANTS[key]
                update_stability_stats(stability_stats[key], masks[key])
                writers[key].write(
                    overlay_mask(
                        frame,
                        masks[key],
                        color=color,
                        alpha=alpha,
                        title=title,
                    )
                )

            processed += 1
            if processed % 100 == 0:
                elapsed = max(0.001, time.time() - started)
                target_frames = int(round(args.duration_sec * output_fps))
                remaining = max(0, target_frames - processed)
                eta = remaining / max(0.001, processed / elapsed)
                print(
                    f"progress={processed}/{target_frames} "
                    f"throughput={processed / elapsed:.2f}fps eta={eta / 60:.1f}min",
                    flush=True,
                )
            if args.max_frames and processed >= args.max_frames:
                break
    finally:
        cap.release()
        for writer in writers.values():
            writer.release()

    elapsed = max(0.001, time.time() - started)
    manifest = {
        "source": str(source_path.resolve()),
        "model": str(model_path.resolve()),
        "start_ms": args.start_ms,
        "requested_duration_sec": args.duration_sec,
        "processed_frames": processed,
        "output_fps": output_fps,
        "output_size": [output_width, output_height],
        "elapsed_sec": round(elapsed, 3),
        "throughput_fps": round(processed / elapsed, 4),
        "yolo_every_output_frames": max(1, int(args.yolo_every)),
        "yolo_runs": yolo_runs,
        "stability": {
            key: summarize_stability_stats(stability_stats[key]) for key in variants
        },
        "variants": {
            key: {
                "name": VARIANTS[key],
                "output": str(output_paths[key].resolve()),
            }
            for key in variants
        },
        "semantic": {
            "model": args.semantic_model,
            "threshold": args.semantic_threshold,
            "run_every_processed_frames": args.semantic_every,
            "runs": semantic_runs,
            "fusion": "YOLO union semantic-near-YOLO; semantic >= 0.50 allowed inside scene guard",
        }
        if "04" in variants
        else None,
        "vos_note": (
            "Portable VOS architecture proxy: YOLO keyframes plus Farneback memory propagation. "
            "It is not a Cutie/XMem/DEVA checkpoint."
        )
        if "05" in variants
        else None,
        "verifier": verifier_metadata if "06" in variants else None,
        "calm_temporal": {
            "rise_alpha": args.calm_rise_alpha,
            "fall_alpha": args.calm_fall_alpha,
            "on_threshold": args.calm_on_threshold,
            "off_threshold": args.calm_off_threshold,
            "close_kernel": args.calm_close_kernel,
            "soft_floor": args.calm_soft_floor,
        }
        if "07" in variants
        else None,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"done processed={processed} elapsed={elapsed:.2f}s "
        f"throughput={processed / elapsed:.2f}fps",
        flush=True,
    )
    print(f"manifest: {manifest_path.resolve()}", flush=True)
    for key in variants:
        print(f"{key}: {output_paths[key].resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
