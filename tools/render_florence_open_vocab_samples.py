from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_pseudo_yolo_dataset import mask_to_yolo_lines  # noqa: E402


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLOR = (0, 170, 255)
BOX_COLOR = (255, 130, 50)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render Florence-2 open-vocabulary segmentation/grounding samples."
    )
    parser.add_argument("--images", required=True, help="Folder of source frames.")
    parser.add_argument("--output-dir", default="outputs/open_vocab_florence2")
    parser.add_argument("--model", default="microsoft/Florence-2-base-ft")
    parser.add_argument("--max-images", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--panel-width", type=int, default=520)
    parser.add_argument("--florence-size", type=int, default=768)
    parser.add_argument("--class-id", type=int, default=1)
    parser.add_argument("--min-area", type=int, default=450)
    parser.add_argument(
        "--prompts",
        default="muddy flood water|brown flood water|road covered with flood water|standing water on road|large puddle on road",
        help="Prompt list separated by '|'.",
    )
    parser.add_argument(
        "--tasks",
        default="segmentation,grounding",
        help="Comma-separated: segmentation,grounding.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    render_dir = out_dir / "images"
    label_dir = out_dir / "labels"
    mask_dir = out_dir / "masks"
    for directory in (render_dir, label_dir, mask_dir):
        directory.mkdir(parents=True, exist_ok=True)
    write_data_yaml(out_dir)

    image_paths = select_balanced(
        [path for path in sorted(Path(args.images).iterdir()) if path.suffix.lower() in IMAGE_SUFFIXES],
        args.max_images,
    )
    if not image_paths:
        raise SystemExit(f"no images found in: {args.images}")

    import torch
    from PIL import Image
    from transformers import (
        AutoModelForCausalLM,
        AutoProcessor,
        PretrainedConfig,
        PreTrainedTokenizerBase,
    )

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"loading {args.model} on {device} ...", flush=True)
    # Florence-2 remote code expects this legacy config attribute. Some newer
    # development builds of transformers no longer create it by default.
    if not hasattr(PretrainedConfig(), "forced_bos_token_id"):
        setattr(PretrainedConfig, "forced_bos_token_id", None)
    if not hasattr(PreTrainedTokenizerBase, "_florence_additional_special_tokens_compat"):
        original_getattr = PreTrainedTokenizerBase.__getattr__

        def florence_getattr(self, key):
            if key == "additional_special_tokens":
                return []
            return original_getattr(self, key)

        PreTrainedTokenizerBase.__getattr__ = florence_getattr
        PreTrainedTokenizerBase._florence_additional_special_tokens_compat = True
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    prompts = [prompt.strip() for prompt in args.prompts.split("|") if prompt.strip()]
    tasks = {part.strip().lower() for part in args.tasks.split(",") if part.strip()}
    rows = []
    records = []
    for idx, image_path in enumerate(image_paths):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        florence_size = max(224, int(args.florence_size))
        florence_pil = pil.resize((florence_size, florence_size))
        mask = np.zeros((height, width), dtype=np.uint8)
        boxes: list[list[float]] = []
        prompt_records = []
        for text in prompts:
            if "segmentation" in tasks:
                result = run_florence_task(
                    model,
                    processor,
                    florence_pil,
                    "<REFERRING_EXPRESSION_SEGMENTATION>",
                    text,
                    (florence_size, florence_size),
                    device,
                )
                seg_mask, seg_boxes = result_to_mask(result, florence_size, florence_size)
                seg_mask = cv2.resize(seg_mask, (width, height), interpolation=cv2.INTER_NEAREST)
                mask = cv2.bitwise_or(mask, seg_mask)
                boxes.extend(scale_boxes(seg_boxes, width / florence_size, height / florence_size))
                prompt_records.append({"task": "segmentation", "prompt": text, "result": summarize_result(result)})
            if "grounding" in tasks:
                result = run_florence_task(
                    model,
                    processor,
                    florence_pil,
                    "<CAPTION_TO_PHRASE_GROUNDING>",
                    text,
                    (florence_size, florence_size),
                    device,
                )
                box_mask, seg_boxes = result_to_mask(result, florence_size, florence_size)
                box_mask = cv2.resize(box_mask, (width, height), interpolation=cv2.INTER_NEAREST)
                mask = cv2.bitwise_or(mask, box_mask)
                boxes.extend(scale_boxes(seg_boxes, width / florence_size, height / florence_size))
                prompt_records.append({"task": "grounding", "prompt": text, "result": summarize_result(result)})

        mask = clean_mask(mask, args.min_area)
        lines = mask_to_yolo_lines(mask, args.class_id, args.min_area)
        (label_dir / f"{image_path.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        cv2.imwrite(str(mask_dir / f"{image_path.stem}.png"), mask)
        panel = make_panel(frame, mask, boxes, f"{image_path.stem} labels={len(lines)}", args.panel_width)
        cv2.imwrite(str(render_dir / f"{idx:03d}_{image_path.stem}.jpg"), panel)
        rows.append(panel)
        records.append(
            {
                "image": image_path.name,
                "labels": len(lines),
                "mask_area": int(cv2.countNonZero(mask)),
                "boxes": len(boxes),
                "prompts": prompt_records,
            }
        )
        print(f"[{idx + 1}/{len(image_paths)}] {image_path.name} labels={len(lines)} area={cv2.countNonZero(mask)}", flush=True)

    (out_dir / "meta.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        cv2.imwrite(str(out_dir / "contact_sheet.jpg"), concat_rows(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"saved contact sheet: {(out_dir / 'contact_sheet.jpg').resolve()}", flush=True)
    return 0


def run_florence_task(model, processor, image, task: str, text: str, image_size: tuple[int, int], device: str) -> dict:
    import torch

    prompt = task + text
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
            do_sample=False,
        )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    try:
        parsed = processor.post_process_generation(generated_text, task=task, image_size=image_size)
    except Exception as exc:  # noqa: BLE001
        return {"raw": generated_text, "error": str(exc)}
    return parsed.get(task, parsed)


def result_to_mask(result: Any, width: int, height: int) -> tuple[np.ndarray, list[list[float]]]:
    mask = np.zeros((height, width), dtype=np.uint8)
    boxes: list[list[float]] = []
    for polygon in iter_polygons(result):
        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(points) >= 3:
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)
            cv2.fillPoly(mask, [points.astype(np.int32)], 255)
    for box in iter_boxes(result):
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = [float(value) for value in box[:4]]
        x1 = int(np.clip(x1, 0, width - 1))
        x2 = int(np.clip(x2, 0, width - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        y2 = int(np.clip(y2, 0, height - 1))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)
    return mask, boxes


def scale_boxes(boxes: list[list[float]], sx: float, sy: float) -> list[list[float]]:
    return [[box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy] for box in boxes]


def iter_polygons(value: Any):
    if isinstance(value, dict):
        for key in ("polygons", "polygon"):
            if key in value:
                yield from iter_polygons(value[key])
        for key, item in value.items():
            if key in {"bboxes", "boxes", "bbox"}:
                continue
            if isinstance(item, dict | list | tuple):
                yield from iter_polygons(item)
    elif isinstance(value, list | tuple):
        if looks_like_polygon(value):
            yield flatten_polygon(value)
        else:
            for item in value:
                yield from iter_polygons(item)


def iter_boxes(value: Any):
    if isinstance(value, dict):
        for key in ("bboxes", "boxes", "bbox"):
            if key in value:
                yield from iter_boxes(value[key])
        for key, item in value.items():
            if key in {"polygons", "polygon"}:
                continue
            if isinstance(item, dict | list | tuple):
                yield from iter_boxes(item)
    elif isinstance(value, list | tuple):
        if len(value) >= 4 and all(is_number(item) for item in value[:4]) and not looks_like_polygon(value):
            yield list(value[:4])
        else:
            for item in value:
                yield from iter_boxes(item)


def looks_like_polygon(value: Any) -> bool:
    flat = flatten_polygon(value)
    return len(flat) >= 6 and len(flat) % 2 == 0


def flatten_polygon(value: Any) -> list[float]:
    flat: list[float] = []
    if isinstance(value, list | tuple):
        for item in value:
            if is_number(item):
                flat.append(float(item))
            elif isinstance(item, list | tuple):
                flat.extend(flatten_polygon(item))
    return flat


def is_number(value: Any) -> bool:
    return isinstance(value, int | float | np.integer | np.floating)


def clean_mask(mask: np.ndarray, min_area: int) -> np.ndarray:
    if cv2.countNonZero(mask) == 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    labels, stats = cv2.connectedComponentsWithStats(mask, 8)[1:3]
    cleaned = np.zeros_like(mask)
    for label_id in range(1, stats.shape[0]):
        if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels == label_id] = 255
    return cleaned


def make_panel(frame: np.ndarray, mask: np.ndarray, boxes: list[list[float]], title: str, width: int) -> np.ndarray:
    overlay = frame.copy()
    if cv2.countNonZero(mask) > 0:
        tint = overlay.copy()
        tint[mask > 0] = COLOR
        cv2.addWeighted(tint, 0.38, overlay, 0.62, 0, overlay)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, COLOR, 2, cv2.LINE_AA)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), BOX_COLOR, 2)
    return concat_panels([label_panel(frame, "original", width), label_panel(overlay, title, width, COLOR)])


def label_panel(image: np.ndarray, title: str, width: int, color=(255, 255, 255)) -> np.ndarray:
    resized = cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
    panel = cv2.copyMakeBorder(resized, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(panel, title[:90], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return panel


def concat_panels(panels: list[np.ndarray]) -> np.ndarray:
    height = max(panel.shape[0] for panel in panels)
    padded = []
    for panel in panels:
        if panel.shape[0] < height:
            panel = cv2.vconcat([panel, np.full((height - panel.shape[0], panel.shape[1], 3), 30, dtype=np.uint8)])
        padded.append(panel)
    sep = np.full((height, 6, 3), 35, dtype=np.uint8)
    row = padded[0]
    for panel in padded[1:]:
        row = cv2.hconcat([row, sep, panel])
    return row


def concat_rows(rows: list[np.ndarray]) -> np.ndarray:
    width = max(row.shape[1] for row in rows)
    padded = []
    for row in rows:
        if row.shape[1] < width:
            row = cv2.hconcat([row, np.full((row.shape[0], width - row.shape[1], 3), 30, dtype=np.uint8)])
        padded.append(row)
    sep = np.full((8, width, 3), 35, dtype=np.uint8)
    result = padded[0]
    for row in padded[1:]:
        result = cv2.vconcat([result, sep, row])
    return result


def select_balanced(paths: list[Path], max_images: int) -> list[Path]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        groups[group_name(path.stem)].append(path)
    selected: list[Path] = []
    keys = sorted(groups)
    cursor = {key: 0 for key in keys}
    while len(selected) < max_images and keys:
        progressed = False
        for key in keys:
            group = groups[key]
            if cursor[key] < len(group) and len(selected) < max_images:
                selected.append(group[cursor[key]])
                cursor[key] += max(1, len(group) // max(1, math.ceil(max_images / max(1, len(keys)))))
                progressed = True
        if not progressed:
            break
    return selected[:max_images]


def group_name(stem: str) -> str:
    if stem.startswith("hakpa_harbor"):
        return "hakpa_harbor"
    if stem.startswith("yeongildae"):
        return "yeongildae"
    if stem.startswith("ytn"):
        return "ytn"
    return stem.split("_")[0]


def summarize_result(result: Any) -> dict:
    return {
        "polygons": sum(1 for _ in iter_polygons(result)),
        "boxes": sum(1 for _ in iter_boxes(result)),
        "keys": sorted(result.keys()) if isinstance(result, dict) else type(result).__name__,
    }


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


if __name__ == "__main__":
    raise SystemExit(main())
