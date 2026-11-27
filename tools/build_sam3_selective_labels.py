from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.water_edge_segmenter import parse_polygons, surface_preset_polygons  # noqa: E402
from tools.build_pseudo_yolo_dataset import mask_to_yolo_lines  # noqa: E402
from tools.label_muddy_from_seed import make_odd_kernel, polygons_to_mask  # noqa: E402


ACCEPT_COLOR = (0, 170, 255)
RAW_COLOR = (200, 90, 255)
YOLO_COLOR = (255, 255, 0)
REJECT_COLOR = (90, 90, 255)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create high-confidence YOLO segmentation label candidates from SAM3. "
            "Frames are saved only when SAM3 masks pass quality filters."
        )
    )
    parser.add_argument("--source", required=True, help="Video path.")
    parser.add_argument("--output-dir", default="datasets/sam3_selective_labels")
    parser.add_argument("--start-ms", type=float, default=0.0)
    parser.add_argument("--end-ms", type=float, default=0.0)
    parser.add_argument("--every-sec", type=float, default=5.0)
    parser.add_argument("--scan-frames", type=int, default=30, help="Number of sampled frames to inspect.")
    parser.add_argument("--max-accepted", type=int, default=20, help="Stop after this many accepted labels. 0 disables.")
    parser.add_argument("--frame-scale", type=float, default=1.0)
    parser.add_argument("--class-id", type=int, default=1)

    parser.add_argument("--sam3-model", default="facebook/sam3")
    parser.add_argument(
        "--prompts",
        default="muddy water|brown flood water|flooded road surface|standing water on road|road covered with flood water",
        help="Prompt list separated by '|'.",
    )
    parser.add_argument("--thresholds", default="0.55,0.45,0.35,0.25")
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--mask-threshold", type=float, default=0.5)

    parser.add_argument(
        "--surface-preset",
        default="none",
        choices=(
            "none",
            "yeongildae",
            "yeongildae-road",
            "yeongildae-road-strict",
            "hakpa-harbor-road",
        ),
    )
    parser.add_argument(
        "--surface-polygon",
        default=None,
        help="Additional normalized valid polygons, e.g. '0,0.4 1,0.2 1,1 0,1'. Use ';' for multiple.",
    )
    parser.add_argument(
        "--forbid-polygon",
        default=None,
        help="Normalized polygons to subtract from the valid surface.",
    )
    parser.add_argument("--min-surface-keep-ratio", type=float, default=0.70)
    parser.add_argument("--min-area", type=int, default=900)
    parser.add_argument(
        "--max-surface-area-frac",
        type=float,
        default=0.55,
        help="Reject a single SAM3 mask if it covers more than this fraction of the valid surface.",
    )
    parser.add_argument("--merge-close", type=int, default=7)
    parser.add_argument("--fill-holes", action="store_true")

    parser.add_argument("--yolo-model", default=None, help="Optional YOLO model used only as a safety guard/overlay.")
    parser.add_argument("--yolo-conf", type=float, default=0.15)
    parser.add_argument("--yolo-imgsz", type=int, default=512)
    parser.add_argument("--yolo-device", default="cpu")
    parser.add_argument("--yolo-classes", default="1")
    parser.add_argument(
        "--min-yolo-overlap",
        type=float,
        default=0.0,
        help="If >0, accepted SAM3 masks must overlap YOLO by this fraction of SAM mask area.",
    )

    parser.add_argument("--save-rejected", action="store_true", help="Save rejected-frame overlays for review.")
    parser.add_argument("--contact-sheet-width", type=int, default=920)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output directory and continue after the last recorded timestamp.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    prompts = [part.strip() for part in args.prompts.split("|") if part.strip()]
    thresholds = sorted(
        [float(part.strip()) for part in args.thresholds.split(",") if part.strip()],
        reverse=True,
    )
    if not prompts:
        raise SystemExit("at least one prompt is required")
    if not thresholds:
        raise SystemExit("at least one threshold is required")

    out_dir = Path(args.output_dir)
    image_dir = out_dir / "images"
    label_dir = out_dir / "labels"
    overlay_dir = out_dir / "overlays"
    all_overlay_dir = out_dir / "overlays_all"
    rejected_dir = out_dir / "overlays_rejected"
    for directory in (image_dir, label_dir, overlay_dir, all_overlay_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if args.save_rejected:
        rejected_dir.mkdir(parents=True, exist_ok=True)
    write_data_yaml(out_dir)

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"failed to open source: {args.source}")

    valid_polygons = merge_polygons(
        surface_preset_polygons(args.surface_preset),
        parse_polygons(args.surface_polygon),
    )
    forbid_polygons = parse_polygons(args.forbid_polygon)
    yolo = load_yolo(args.yolo_model)
    yolo_classes = parse_class_ids(args.yolo_classes)

    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.sam3_model} on {device} ...", flush=True)
    t0 = time.time()
    model = Sam3Model.from_pretrained(args.sam3_model).to(device)
    model.eval()
    processor = Sam3Processor.from_pretrained(args.sam3_model)
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)

    step_ms = max(1.0, args.every_sec * 1000.0)
    metadata_path = out_dir / "meta.jsonl"
    processed, accepted, rejected, last_pos_ms = read_existing_progress(metadata_path) if args.resume else (0, 0, 0, None)
    seek_ms = max(0.0, args.start_ms)
    if last_pos_ms is not None:
        seek_ms = max(seek_ms, last_pos_ms + step_ms)
        print(
            f"resume: processed={processed} accepted={accepted} rejected={rejected} next_ms={seek_ms:.0f}",
            flush=True,
        )

    meta_mode = "a" if args.resume else "w"
    with metadata_path.open(meta_mode, encoding="utf-8") as meta_file:
        while processed < args.scan_frames:
            if args.max_accepted > 0 and accepted >= args.max_accepted:
                break
            if args.end_ms > 0 and seek_ms > args.end_ms:
                break
            frame, pos_ms = read_seek_frame(cap, seek_ms)
            seek_ms += step_ms
            if frame is None or pos_ms is None:
                break
            frame = resize_frame(frame, args.frame_scale)
            surface_mask = build_surface_mask(frame.shape[:2], valid_polygons, forbid_polygons)
            yolo_mask = predict_yolo_mask(
                yolo=yolo,
                frame=frame,
                conf=args.yolo_conf,
                imgsz=args.yolo_imgsz,
                device=args.yolo_device,
                classes=yolo_classes,
            )

            raw_mask, accepted_mask, candidates = run_sam3_frame(
                frame=frame,
                processor=processor,
                model=model,
                device=device,
                prompts=prompts,
                thresholds=thresholds,
                args=args,
                surface_mask=surface_mask,
                yolo_mask=yolo_mask,
            )
            accepted_mask = postprocess_mask(
                accepted_mask,
                min_area=args.min_area,
                close_kernel=args.merge_close,
                fill_holes=args.fill_holes,
            )
            label_lines = mask_to_yolo_lines(accepted_mask, class_id=args.class_id, min_area=args.min_area)
            is_accepted = bool(label_lines)
            status = "accepted" if is_accepted else "rejected"
            index = accepted if is_accepted else rejected
            stem = f"sam3_{status}_{index:05d}_{int(pos_ms):08d}ms"

            overlay = draw_overlay(
                frame=frame,
                raw_mask=raw_mask,
                accepted_mask=accepted_mask,
                yolo_mask=yolo_mask,
                stem=stem,
                candidates=candidates,
            )
            cv2.imwrite(str(all_overlay_dir / f"{stem}.jpg"), overlay)

            record = {
                "name": stem,
                "status": status,
                "pos_ms": float(pos_ms),
                "labels": len(label_lines),
                "candidates": candidates,
                "accepted_area": int(cv2.countNonZero(accepted_mask)),
                "raw_area": int(cv2.countNonZero(raw_mask)),
                "yolo_area": int(cv2.countNonZero(yolo_mask)),
            }
            meta_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            meta_file.flush()

            if is_accepted:
                cv2.imwrite(str(image_dir / f"{stem}.jpg"), frame)
                (label_dir / f"{stem}.txt").write_text(
                    "\n".join(label_lines) + "\n",
                    encoding="utf-8",
                )
                cv2.imwrite(str(overlay_dir / f"{stem}.jpg"), overlay)
                accepted += 1
            else:
                rejected += 1
                if args.save_rejected:
                    cv2.imwrite(str(rejected_dir / f"{stem}.jpg"), overlay)

            processed += 1
            print(
                f"[{processed}/{args.scan_frames}] {stem} "
                f"accepted={accepted} rejected={rejected} labels={len(label_lines)} "
                f"cands={len(candidates)}",
                flush=True,
            )

    cap.release()
    contact_path = build_contact_sheet(all_overlay_dir, out_dir / "contact_sheet.jpg", args.contact_sheet_width)
    print(
        f"done processed={processed} accepted={accepted} rejected={rejected} "
        f"dataset={out_dir.resolve()}",
        flush=True,
    )
    if contact_path:
        print(f"contact_sheet={contact_path}", flush=True)
    return 0


def read_existing_progress(metadata_path: Path) -> tuple[int, int, int, float | None]:
    if not metadata_path.exists():
        return 0, 0, 0, None
    processed = accepted = rejected = 0
    last_pos_ms = None
    for raw_line in metadata_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        processed += 1
        if record.get("status") == "accepted":
            accepted += 1
        else:
            rejected += 1
        if "pos_ms" in record:
            last_pos_ms = float(record["pos_ms"])
    return processed, accepted, rejected, last_pos_ms


def write_data_yaml(out_dir: Path) -> None:
    (out_dir / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {out_dir.resolve().as_posix()}",
                "train: images",
                "val: images",
                "",
                "names:",
                "  0: water",
                "  1: muddy_water",
                "",
            ]
        ),
        encoding="utf-8",
    )


def merge_polygons(*items):
    merged = []
    for item in items:
        if item:
            merged.extend(item)
    return tuple(merged)


def load_yolo(model_path: str | None):
    if not model_path:
        return None
    from ultralytics import YOLO

    path = Path(model_path)
    return YOLO(str(path if path.is_absolute() else ROOT / path))


def parse_class_ids(value: str) -> list[int] | None:
    value = value.strip()
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def read_seek_frame(cap: cv2.VideoCapture, target_ms: float):
    for pos_ms in [target_ms + offset for offset in (0, 250, 500, 1000, 2000, 4000)]:
        if pos_ms > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, pos_ms)
        ok, frame = cap.read()
        if ok:
            return frame, pos_ms
    return None, None


def resize_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    scale = max(0.1, min(1.0, float(scale)))
    if scale >= 0.999:
        return frame
    width = max(1, int(round(frame.shape[1] * scale)))
    height = max(1, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def build_surface_mask(shape: tuple[int, int], valid_polygons, forbid_polygons) -> np.ndarray:
    height, width = shape
    if valid_polygons:
        mask = polygons_to_mask(valid_polygons, shape)
    else:
        mask = np.full((height, width), 255, dtype=np.uint8)
    if forbid_polygons:
        forbid = polygons_to_mask(forbid_polygons, shape)
        mask[forbid > 0] = 0
    return mask


def predict_yolo_mask(yolo, frame, conf: float, imgsz: int, device: str, classes: list[int] | None) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if yolo is None:
        return mask
    result = yolo.predict(
        frame,
        conf=conf,
        imgsz=imgsz,
        device=device,
        classes=classes,
        verbose=False,
    )[0]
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


def run_sam3_frame(
    frame: np.ndarray,
    processor,
    model,
    device: str,
    prompts: list[str],
    thresholds: list[float],
    args,
    surface_mask: np.ndarray,
    yolo_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    import torch
    from PIL import Image

    height, width = frame.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    raw_union = np.zeros((height, width), dtype=np.uint8)
    accepted_union = np.zeros((height, width), dtype=np.uint8)
    candidate_records: list[dict] = []
    surface_area = max(1, int(cv2.countNonZero(surface_mask)))

    for prompt in prompts:
        inputs = processor(images=pil, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        target_sizes = inputs.get("original_sizes").tolist()
        for threshold in thresholds:
            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=args.mask_threshold,
                target_sizes=target_sizes,
            )[0]
            masks = results.get("masks", [])
            scores = results.get("scores", [])
            for index, mask_tensor in enumerate(masks):
                score = float(scores[index]) if index < len(scores) else float(threshold)
                raw_mask = tensor_mask_to_u8(mask_tensor, width, height)
                raw_area = int(cv2.countNonZero(raw_mask))
                if raw_area <= 0:
                    continue
                raw_union = cv2.bitwise_or(raw_union, raw_mask)

                clipped = cv2.bitwise_and(raw_mask, surface_mask)
                clipped_area = int(cv2.countNonZero(clipped))
                keep_ratio = clipped_area / max(1, raw_area)
                surface_frac = clipped_area / surface_area
                yolo_overlap = overlap_ratio(clipped, yolo_mask)
                reasons = []
                if score < args.min_score:
                    reasons.append("low_score")
                if clipped_area < args.min_area:
                    reasons.append("small_area")
                if surface_frac > args.max_surface_area_frac:
                    reasons.append("too_large")
                if keep_ratio < args.min_surface_keep_ratio:
                    reasons.append("mostly_outside_surface")
                if args.min_yolo_overlap > 0 and yolo_overlap < args.min_yolo_overlap:
                    reasons.append("low_yolo_overlap")

                accepted = not reasons
                if accepted:
                    accepted_union = cv2.bitwise_or(accepted_union, clipped)
                candidate_records.append(
                    {
                        "prompt": prompt,
                        "threshold": float(threshold),
                        "score": round(score, 4),
                        "raw_area": raw_area,
                        "clipped_area": clipped_area,
                        "surface_keep_ratio": round(keep_ratio, 4),
                        "surface_area_frac": round(surface_frac, 4),
                        "yolo_overlap": round(yolo_overlap, 4),
                        "accepted": accepted,
                        "reasons": reasons,
                    }
                )
    return raw_union, accepted_union, candidate_records


def tensor_mask_to_u8(mask_tensor, width: int, height: int) -> np.ndarray:
    mask = np.asarray(mask_tensor.detach().cpu().numpy()).astype(bool)
    if mask.shape != (height, width):
        mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask.astype(np.uint8) * 255


def overlap_ratio(mask: np.ndarray, guard_mask: np.ndarray) -> float:
    area = int(cv2.countNonZero(mask))
    if area == 0 or cv2.countNonZero(guard_mask) == 0:
        return 0.0
    intersection = cv2.bitwise_and(mask, guard_mask)
    return int(cv2.countNonZero(intersection)) / area


def postprocess_mask(mask: np.ndarray, min_area: int, close_kernel: int, fill_holes: bool) -> np.ndarray:
    out = mask.copy()
    if close_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, make_odd_kernel(close_kernel))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    if fill_holes:
        out = fill_binary_holes(out)
    labels, stats = cv2.connectedComponentsWithStats(out, 8)[1:3]
    cleaned = np.zeros_like(out)
    for label_id in range(1, stats.shape[0]):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= min_area:
            cleaned[labels == label_id] = 255
    return cleaned


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def draw_overlay(
    frame: np.ndarray,
    raw_mask: np.ndarray,
    accepted_mask: np.ndarray,
    yolo_mask: np.ndarray,
    stem: str,
    candidates: list[dict],
) -> np.ndarray:
    out = frame.copy()
    tint(out, raw_mask, RAW_COLOR, 0.18)
    tint(out, yolo_mask, YOLO_COLOR, 0.18)
    tint(out, accepted_mask, ACCEPT_COLOR, 0.38)
    draw_contours(out, raw_mask, RAW_COLOR, 1)
    draw_contours(out, yolo_mask, YOLO_COLOR, 1)
    draw_contours(out, accepted_mask, ACCEPT_COLOR, 3)

    accepted_count = sum(1 for item in candidates if item["accepted"])
    rejected_count = len(candidates) - accepted_count
    top_score = max([item["score"] for item in candidates], default=0.0)
    bar = cv2.copyMakeBorder(out, 46, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    title = (
        f"{stem} | accepted_masks={accepted_count} rejected={rejected_count} "
        f"top={top_score:.2f} final_area={cv2.countNonZero(accepted_mask)}"
    )
    cv2.putText(bar, title[:150], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    legend = "orange=accepted SAM3 | magenta=raw SAM3 | cyan=YOLO guard"
    cv2.putText(bar, legend, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)
    return bar


def tint(image: np.ndarray, mask: np.ndarray, color, alpha: float) -> None:
    if cv2.countNonZero(mask) == 0:
        return
    overlay = image.copy()
    overlay[mask > 0] = color
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)


def draw_contours(image: np.ndarray, mask: np.ndarray, color, thickness: int) -> None:
    if cv2.countNonZero(mask) == 0:
        return
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, thickness, cv2.LINE_AA)


def build_contact_sheet(src_dir: Path, out_path: Path, panel_width: int) -> Path | None:
    paths = sorted(src_dir.glob("*.jpg"))
    if not paths:
        return None
    panels = []
    for path in paths[:24]:
        image = cv2.imread(str(path))
        if image is None:
            continue
        height = int(image.shape[0] * panel_width / image.shape[1])
        panels.append(cv2.resize(image, (panel_width, height), interpolation=cv2.INTER_AREA))
    if not panels:
        return None
    rows = []
    target_width = panel_width * 2 + 8
    for index in range(0, len(panels), 2):
        row = panels[index]
        if index + 1 < len(panels):
            separator = np.full((row.shape[0], 8, 3), 30, dtype=np.uint8)
            row = cv2.hconcat([row, separator, panels[index + 1]])
        elif row.shape[1] < target_width:
            pad = np.full((row.shape[0], target_width - row.shape[1], 3), 30, dtype=np.uint8)
            row = cv2.hconcat([row, pad])
        rows.append(row)
    contact = cv2.vconcat(rows)
    cv2.imwrite(str(out_path), contact)
    return out_path.resolve()


if __name__ == "__main__":
    raise SystemExit(main())
