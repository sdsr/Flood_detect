from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.water_edge_segmenter import surface_preset_polygons  # noqa: E402
from tools.build_auto_label_candidates import build_surface_mask, postprocess_mask  # noqa: E402
from tools.build_pseudo_yolo_dataset import mask_to_yolo_lines  # noqa: E402
from tools.label_muddy_from_seed import cleanup_mask, threshold_muddy  # noqa: E402


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MASK_COLOR = (0, 170, 255)
SEED_COLOR = (200, 90, 255)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render DINO feature-clustering pseudo-label samples for muddy-water review."
    )
    parser.add_argument("--images", required=True, help="Folder containing source frames.")
    parser.add_argument("--output-dir", default="outputs/research/dino_feature_clustering")
    parser.add_argument("--model", default="facebook/dinov2-small")
    parser.add_argument("--max-images", type=int, default=15)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--panel-width", type=int, default=520)
    parser.add_argument("--clusters", type=int, default=6)
    parser.add_argument("--min-area", type=int, default=450)
    parser.add_argument("--close-kernel", type=int, default=11)
    parser.add_argument("--class-id", type=int, default=1)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    image_dir = Path(args.images)
    if not image_dir.exists():
        raise SystemExit(f"image folder not found: {image_dir}")

    out_dir = Path(args.output_dir)
    render_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    label_dir = out_dir / "labels"
    for directory in (render_dir, mask_dir, label_dir):
        directory.mkdir(parents=True, exist_ok=True)
    write_data_yaml(out_dir)

    paths = select_balanced(
        [path for path in sorted(image_dir.iterdir()) if path.suffix.lower() in IMAGE_SUFFIXES],
        args.max_images,
    )
    if not paths:
        raise SystemExit(f"no images found in: {image_dir}")

    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    print(f"loading {args.model} on {device} ...", flush=True)
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)
    model.eval()

    rows = []
    for index, path in enumerate(paths):
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"skip unreadable image: {path}", flush=True)
            continue

        mask, seed_mask = predict_mask(frame, path.stem, processor, model, device, args)
        label_lines = mask_to_yolo_lines(mask, class_id=args.class_id, min_area=args.min_area)
        (label_dir / f"{path.stem}.txt").write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )
        cv2.imwrite(str(mask_dir / f"{path.stem}.png"), mask)
        panel = make_panel(frame, seed_mask, mask, f"{path.stem} labels={len(label_lines)}", args.panel_width)
        render_path = render_dir / f"{index:03d}_{path.stem}.jpg"
        cv2.imwrite(str(render_path), panel)
        rows.append(panel)
        print(f"saved {render_path}", flush=True)

    if rows:
        sheet = concat_rows(rows)
        cv2.imwrite(str(out_dir / "contact_sheet.jpg"), sheet)
        print(f"saved contact sheet: {(out_dir / 'contact_sheet.jpg').resolve()}", flush=True)
    (out_dir / "README.txt").write_text(
        "\n".join(
            [
                "DINO feature clustering pseudo-label sample",
                f"model: {args.model}",
                "method: cluster DINO patch embeddings, then keep clusters overlapping the muddy HSV seed.",
                "magenta: HSV seed, orange: DINO-selected cluster mask",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return 0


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


def predict_mask(frame, stem: str, processor, model, device: str, args) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from PIL import Image

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    inputs = processor(images=pil, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    patch_tokens = outputs.last_hidden_state[:, 1:, :][0].detach().cpu().numpy().astype(np.float32)
    pixel_values = inputs["pixel_values"]
    patch_size = int(getattr(model.config, "patch_size", 14))
    grid_h = int(pixel_values.shape[-2] // patch_size)
    grid_w = int(pixel_values.shape[-1] // patch_size)
    if patch_tokens.shape[0] != grid_h * grid_w:
        side = int(round(math.sqrt(patch_tokens.shape[0])))
        grid_h = side
        grid_w = max(1, patch_tokens.shape[0] // max(1, side))
        patch_tokens = patch_tokens[: grid_h * grid_w]

    features = patch_tokens.reshape(grid_h * grid_w, -1)
    norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-6
    features = features / norms
    compactness, labels, _centers = cv2.kmeans(
        features.astype(np.float32),
        max(2, int(args.clusters)),
        None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01),
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    del compactness
    cluster_map = labels.reshape(grid_h, grid_w).astype(np.int32)
    cluster_map = cv2.resize(
        cluster_map,
        (frame.shape[1], frame.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

    surface_mask = scene_surface_mask(frame.shape[:2], stem)
    seed_mask = muddy_seed(frame, surface_mask, args)
    seed_area = max(1, int(cv2.countNonZero(seed_mask)))

    chosen = np.zeros(frame.shape[:2], dtype=np.uint8)
    cluster_scores: list[tuple[float, int]] = []
    for cluster_id in range(max(2, int(args.clusters))):
        candidate = np.where(cluster_map == cluster_id, 255, 0).astype(np.uint8)
        candidate = cv2.bitwise_and(candidate, surface_mask)
        area = int(cv2.countNonZero(candidate))
        if area < args.min_area:
            continue
        overlap = int(cv2.countNonZero(cv2.bitwise_and(candidate, seed_mask))) / seed_area
        purity = int(cv2.countNonZero(cv2.bitwise_and(candidate, seed_mask))) / max(1, area)
        score = overlap + 0.75 * purity
        cluster_scores.append((score, cluster_id))
        if overlap > 0.10 or purity > 0.18:
            chosen = cv2.bitwise_or(chosen, candidate)

    if cv2.countNonZero(chosen) < args.min_area and cluster_scores:
        cluster_scores.sort(reverse=True)
        for _score, cluster_id in cluster_scores[:2]:
            candidate = np.where(cluster_map == cluster_id, 255, 0).astype(np.uint8)
            candidate = cv2.bitwise_and(candidate, surface_mask)
            chosen = cv2.bitwise_or(chosen, candidate)

    chosen = postprocess_mask(chosen, args.min_area, args.close_kernel, fill_holes=True)
    return chosen, seed_mask


def scene_surface_mask(shape: tuple[int, int], stem: str) -> np.ndarray:
    if stem.startswith("hakpa_harbor"):
        preset = "hakpa-harbor-road"
    elif stem.startswith("yeongildae"):
        preset = "yeongildae-road-strict"
    else:
        preset = "none"
    polygons = surface_preset_polygons(preset)
    return build_surface_mask(shape, polygons, None)


def muddy_seed(frame: np.ndarray, surface_mask: np.ndarray, args) -> np.ndarray:
    thresholds = (5.0, 65.0, 5.0, 150.0, 55.0, 240.0)
    mask = threshold_muddy(frame, surface_mask, thresholds)
    return cleanup_mask(mask, min_area=args.min_area, open_kernel=1, close_kernel=9)


def make_panel(frame, seed_mask, mask, title: str, width: int) -> np.ndarray:
    base = label_panel(frame, "original", width)
    seed = overlay_panel(frame, seed_mask, SEED_COLOR, "HSV seed", width)
    dino = overlay_panel(frame, mask, MASK_COLOR, title, width)
    return concat_panels([base, seed, dino])


def overlay_panel(frame, mask, color, title: str, width: int) -> np.ndarray:
    image = frame.copy()
    if cv2.countNonZero(mask) > 0:
        overlay = image.copy()
        overlay[mask > 0] = color
        cv2.addWeighted(overlay, 0.38, image, 0.62, 0, image)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA)
    return label_panel(image, f"{title} area={cv2.countNonZero(mask)}", width, color)


def label_panel(image, title: str, width: int, color=(255, 255, 255)) -> np.ndarray:
    resized = cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
    panel = cv2.copyMakeBorder(resized, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(panel, title[:80], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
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
