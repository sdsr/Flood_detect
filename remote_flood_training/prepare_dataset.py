from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
RASTER_SOURCE_SUFFIXES = {".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Candidate:
    source: str
    kind: str
    image_path: Path
    source_file: str
    input_split: str
    label_text: str
    polygons: int
    normalized_image: bool
    force_split: str | None


@dataclass(frozen=True)
class Materialized:
    candidate: Candidate
    pixel_hash: str
    split: str
    output_stem: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge selected flood segmentation labels into one-class YOLO polygons."
    )
    parser.add_argument("--config", default=str(ROOT / "sources.yaml"))
    parser.add_argument("--output", help="Override output_dir from the config.")
    parser.add_argument("--clean", action="store_true", help="Replace an existing prepared output directory.")
    return parser


def normalize_name(value: Any) -> str:
    return re.sub(r"[\s_-]+", "", str(value).strip().casefold())


def safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z가-힣]+", "_", value).strip("_")
    return cleaned or "source"


def configured_force_split(entry: dict[str, Any], source_file: str | None = None) -> str | None:
    value = entry.get("force_split")
    rules = entry.get("split_rules")
    if rules is not None and value is not None and str(value).strip():
        raise ValueError("force_split and split_rules are mutually exclusive")
    if rules is not None:
        if source_file is None:
            raise ValueError("split_rules require a source_file")
        if not isinstance(rules, dict) or not rules:
            raise ValueError("split_rules must be a non-empty mapping of split to regex list")
        matched: set[str] = set()
        for raw_split, raw_patterns in rules.items():
            split = str(raw_split).strip().casefold()
            if split not in SPLITS:
                raise ValueError(f"split_rules key must be one of {SPLITS}, got: {raw_split!r}")
            patterns = [raw_patterns] if isinstance(raw_patterns, str) else raw_patterns
            if not isinstance(patterns, list) or not patterns:
                raise ValueError(f"split_rules[{raw_split!r}] must contain regex patterns")
            for pattern in patterns:
                try:
                    if re.search(str(pattern), source_file):
                        matched.add(split)
                        break
                except re.error as exc:
                    raise ValueError(f"invalid split rule regex {pattern!r}: {exc}") from exc
        if len(matched) != 1:
            raise ValueError(
                f"source file must match exactly one split rule, got {sorted(matched)}: {source_file}"
            )
        return next(iter(matched))
    if value is None or str(value).strip() == "":
        return None
    split = str(value).strip().casefold()
    if split not in SPLITS:
        raise ValueError(f"force_split must be one of {SPLITS}, got: {value!r}")
    return split


def read_config(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"config must contain a mapping: {path}")
    return data


def resolve_from(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def ensure_safe_output(path: Path) -> None:
    resolved = path.resolve()
    prepared_root = (ROOT / "prepared").resolve()
    if resolved == prepared_root or prepared_root not in resolved.parents:
        raise SystemExit(f"output must be a child of {prepared_root}: {resolved}")


def class_lookup(names: Any) -> dict[int, str]:
    if isinstance(names, list):
        return {index: str(name) for index, name in enumerate(names)}
    if isinstance(names, dict):
        result: dict[int, str] = {}
        for key, value in names.items():
            try:
                result[int(key)] = str(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid class id in data.yaml: {key!r}") from exc
        return result
    raise ValueError("data.yaml must contain names as a list or mapping")


def locate_yolo_root(path: Path) -> tuple[Path, Path]:
    if not path.exists():
        raise FileNotFoundError(path)
    yamls = sorted(
        p for p in path.rglob("*.yaml") if p.name.casefold() in {"data.yaml", "dataset.yaml"}
    )
    if not yamls:
        raise FileNotFoundError(f"no data.yaml found under {path}")
    scored: list[tuple[int, int, Path]] = []
    for yaml_path in yamls:
        root = yaml_path.parent
        score = sum(
            int(candidate.exists())
            for candidate in (
                root / "train" / "images",
                root / "valid" / "images",
                root / "val" / "images",
                root / "images" / "train",
            )
        )
        scored.append((-score, len(yaml_path.parts), yaml_path))
    yaml_path = sorted(scored)[0][2]
    return yaml_path.parent, yaml_path


def known_yolo_split_dirs(root: Path) -> dict[str, tuple[Path, Path]]:
    result: dict[str, tuple[Path, Path]] = {}
    for output_split, aliases in {
        "train": ("train",),
        "val": ("valid", "val"),
        "test": ("test",),
    }.items():
        for alias in aliases:
            candidates = (
                (root / alias / "images", root / alias / "labels"),
                (root / "images" / alias, root / "labels" / alias),
            )
            found = next(((images, labels) for images, labels in candidates if images.is_dir()), None)
            if found:
                if not found[1].is_dir():
                    raise FileNotFoundError(f"labels directory not found for {found[0]}: {found[1]}")
                result[output_split] = found
                break
    return result


def yaml_split_dirs(root: Path, yaml_path: Path, data: dict[str, Any]) -> dict[str, tuple[Path, Path]]:
    base = root
    configured_path = data.get("path")
    if configured_path:
        configured = Path(str(configured_path))
        base = configured if configured.is_absolute() else (yaml_path.parent / configured).resolve()
    result: dict[str, tuple[Path, Path]] = {}
    for key, output_split in (("train", "train"), ("val", "val"), ("test", "test")):
        raw = data.get(key)
        if not isinstance(raw, str):
            continue
        images = Path(raw)
        images = images if images.is_absolute() else (base / images).resolve()
        if not images.is_dir():
            continue
        parts = list(images.parts)
        try:
            index = len(parts) - 1 - list(reversed(parts)).index("images")
        except ValueError:
            continue
        parts[index] = "labels"
        labels = Path(*parts)
        if labels.is_dir():
            result[output_split] = (images, labels)
    return result


def parse_yolo_label(
    label_path: Path,
    names: dict[int, str],
    keep_names: set[str],
) -> tuple[str, int, int]:
    if not label_path.is_file():
        raise FileNotFoundError(f"missing label for image: {label_path}")
    kept: list[str] = []
    dropped = 0
    for line_number, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = raw.strip().split()
        if not parts:
            continue
        if len(parts) == 5:
            raise ValueError(
                f"{label_path}:{line_number} is a bounding-box label. "
                "Export this project as YOLOv8/YOLO11 Segmentation."
            )
        if len(parts) < 7 or (len(parts) - 1) % 2:
            raise ValueError(f"invalid YOLO polygon at {label_path}:{line_number}")
        try:
            class_id = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"invalid class id at {label_path}:{line_number}") from exc
        if class_id not in names:
            raise ValueError(f"class id {class_id} is absent from data.yaml: {label_path}:{line_number}")
        try:
            coords = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"invalid coordinate at {label_path}:{line_number}") from exc
        if not all(math.isfinite(value) and -1e-6 <= value <= 1.000001 for value in coords):
            raise ValueError(f"coordinate outside [0,1] at {label_path}:{line_number}")
        if normalize_name(names[class_id]) not in keep_names:
            dropped += 1
            continue
        clipped = [min(1.0, max(0.0, value)) for value in coords]
        kept.append("0 " + " ".join(f"{value:.6f}" for value in clipped))
    text = "\n".join(kept)
    return text, len(kept), dropped


def iter_images(path: Path, suffixes: set[str] = IMAGE_SUFFIXES) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.casefold() in suffixes)


def load_yolo_candidates(entry: dict[str, Any], config_dir: Path) -> tuple[list[Candidate], Counter[str]]:
    source = str(entry["name"])
    source_path = resolve_from(config_dir, str(entry["path"]))
    root, yaml_path = locate_yolo_root(source_path)
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = class_lookup(data.get("names"))
    keep_names = {normalize_name(value) for value in entry.get("keep_classes", [])}
    found_names = {normalize_name(value) for value in names.values()}
    missing = keep_names - found_names
    if missing:
        raise ValueError(
            f"{source}: requested class(es) {sorted(missing)} not in data.yaml names {names}"
        )
    split_dirs = known_yolo_split_dirs(root) or yaml_split_dirs(root, yaml_path, data)
    if not split_dirs:
        raise FileNotFoundError(f"{source}: no YOLO split directories found under {root}")

    keep_empty = bool(entry.get("keep_empty_after_filter", False))
    stats: Counter[str] = Counter()
    candidates: list[Candidate] = []
    for split, (images_dir, labels_dir) in split_dirs.items():
        for image_path in iter_images(images_dir):
            relative = image_path.relative_to(images_dir)
            source_file = image_path.relative_to(root).as_posix()
            label_path = (labels_dir / relative).with_suffix(".txt")
            label_text, polygons, dropped = parse_yolo_label(label_path, names, keep_names)
            stats["images_seen"] += 1
            stats["target_polygons"] += polygons
            stats["other_polygons_dropped"] += dropped
            if not polygons and not keep_empty:
                stats["images_skipped_no_target"] += 1
                continue
            if not polygons:
                stats["confirmed_negative_images"] += 1
            candidates.append(
                Candidate(
                    source=source,
                    kind="yolo_seg",
                    image_path=image_path,
                    source_file=source_file,
                    input_split=split,
                    label_text=label_text,
                    polygons=polygons,
                    normalized_image=False,
                    force_split=configured_force_split(entry, source_file),
                )
            )
    stats["candidates"] = len(candidates)
    return candidates, stats


def locate_semantic_root(path: Path) -> Path:
    csv_files = sorted(path.rglob("_classes.csv"))
    if not csv_files:
        raise FileNotFoundError(f"no _classes.csv found under semantic-mask dataset: {path}")
    split_names = {"train", "valid", "val", "test"}
    dataset_roots = {
        csv_path.parent.parent.resolve()
        for csv_path in csv_files
        if csv_path.parent.name.casefold() in split_names
    }
    if len(dataset_roots) == 1:
        return next(iter(dataset_roots))
    if (path / "_classes.csv").is_file():
        return path
    if len(csv_files) == 1:
        return csv_files[0].parent
    raise ValueError(
        f"ambiguous semantic dataset root under {path}; found class maps at: "
        f"{[str(item) for item in csv_files]}"
    )


def semantic_split_dirs(root: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for split, aliases in {"train": ("train",), "val": ("valid", "val"), "test": ("test",)}.items():
        for alias in aliases:
            direct = root / alias
            if direct.is_dir() and list(direct.rglob("_classes.csv")):
                result[split] = direct
                break
    if result:
        return result
    if (root / "_classes.csv").is_file():
        return {"unsplit": root}
    csv_files = sorted(root.rglob("_classes.csv"))
    if len(csv_files) == 1:
        return {"unsplit": csv_files[0].parent}
    raise FileNotFoundError(f"cannot determine semantic-mask splits under {root}")


def parse_classes_csv(path: Path) -> dict[int, str]:
    result: dict[int, str] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if len(row) < 2:
                continue
            try:
                class_id = int(row[0].strip())
            except ValueError:
                continue
            result[class_id] = row[1].strip()
    if not result:
        raise ValueError(f"no pixel-value class mapping found in {path}")
    return result


def pair_semantic_files(split_dir: Path) -> list[tuple[Path, Path]]:
    images = iter_images(split_dir, RASTER_SOURCE_SUFFIXES)
    masks = sorted(
        p
        for p in split_dir.rglob("*.png")
        if p.is_file() and p.name.casefold() != "_classes.png"
    )
    if not images:
        raise FileNotFoundError(f"no source images found in semantic split: {split_dir}")
    by_stem: dict[str, list[Path]] = defaultdict(list)
    for mask in masks:
        # Roboflow's PNG semantic export names masks as <image_stem>_mask.png.
        # Normalize that documented suffix so each image is paired explicitly
        # instead of relying on the sorted-file fallback.
        mask_stem = mask.stem
        if mask_stem.casefold().endswith("_mask"):
            mask_stem = mask_stem[:-5]
        by_stem[mask_stem].append(mask)
    pairs: list[tuple[Path, Path]] = []
    unmatched: list[Path] = []
    for image_path in images:
        options = by_stem.get(image_path.stem, [])
        if len(options) == 1:
            pairs.append((image_path, options[0]))
        else:
            unmatched.append(image_path)
    if not unmatched and len(pairs) == len(images):
        return pairs
    if len(images) == len(masks):
        print(
            f"WARNING: {split_dir}: mask stems do not match images; "
            "using Roboflow's documented sorted-file pairing."
        )
        return list(zip(sorted(images), sorted(masks)))
    raise ValueError(
        f"cannot pair semantic files in {split_dir}: {len(images)} images, {len(masks)} masks, "
        f"{len(unmatched)} unmatched images"
    )


def read_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"failed to read mask: {path}")
    if mask.ndim == 3:
        if mask.shape[2] == 4:
            mask = mask[:, :, :3]
        if not (np.array_equal(mask[:, :, 0], mask[:, :, 1]) and np.array_equal(mask[:, :, 0], mask[:, :, 2])):
            raise ValueError(f"mask is color-coded instead of class-id grayscale: {path}")
        mask = mask[:, :, 0]
    return mask


def parse_rgb(value: Any, label: str) -> tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be an RGB triplet, got: {value!r}")
    try:
        color = tuple(int(component) for component in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain integer RGB values: {value!r}") from exc
    if any(component < 0 or component > 255 for component in color):
        raise ValueError(f"{label} values must be in [0,255], got: {value!r}")
    return color


def read_binary_mask(path: Path, entry: dict[str, Any]) -> np.ndarray:
    raw_colors = entry.get("foreground_colors_rgb")
    if raw_colors is None:
        return read_mask(path) != 0
    if not isinstance(raw_colors, list) or not raw_colors:
        raise ValueError("foreground_colors_rgb must be a non-empty list of RGB triplets")
    if len(raw_colors) == 3 and all(isinstance(value, (int, float)) for value in raw_colors):
        raw_colors = [raw_colors]
    foreground_colors = [
        parse_rgb(value, f"foreground_colors_rgb[{index}]")
        for index, value in enumerate(raw_colors)
    ]
    background_color = parse_rgb(entry.get("background_color_rgb", [0, 0, 0]), "background_color_rgb")
    if background_color in foreground_colors:
        raise ValueError("background_color_rgb must differ from foreground_colors_rgb")

    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"failed to read mask: {path}")
    if mask.ndim == 2:
        # UW-Bench stores verified dry/negative masks as a single-channel
        # all-zero PNG even though positive masks use the configured RGB palette.
        if np.any(mask != 0):
            values = np.unique(mask)[:20].tolist()
            raise ValueError(
                f"configured RGB dataset has a nonzero grayscale mask {values}: {path}"
            )
        return np.zeros(mask.shape, dtype=bool)
    if mask.ndim != 3 or mask.shape[2] not in {3, 4}:
        raise ValueError(f"configured RGB mask is not a 3/4-channel image: {path}")
    bgr = mask[:, :, :3]
    rgb = bgr[:, :, ::-1]
    background = np.all(rgb == np.asarray(background_color, dtype=np.uint8), axis=2)
    foreground = np.zeros(background.shape, dtype=bool)
    for color in foreground_colors:
        foreground |= np.all(rgb == np.asarray(color, dtype=np.uint8), axis=2)
    unknown = ~(background | foreground)
    if np.any(unknown):
        unexpected = np.unique(rgb[unknown].reshape(-1, 3), axis=0)[:20].tolist()
        raise ValueError(f"binary mask contains unconfigured RGB colors {unexpected}: {path}")
    return foreground


def image_size_after_exif(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        oriented = ImageOps.exif_transpose(image)
        return oriented.size


def mask_to_yolo(
    binary: np.ndarray,
    min_area: int,
    epsilon_ratio: float,
) -> tuple[str, int]:
    height, width = binary.shape[:2]
    contours, _ = cv2.findContours(
        (binary.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    lines: list[str] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        epsilon = max(0.5, epsilon_ratio * perimeter)
        polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(polygon) < 3:
            continue
        coords: list[str] = []
        for x, y in polygon:
            coords.append(f"{min(1.0, max(0.0, float(x) / width)):.6f}")
            coords.append(f"{min(1.0, max(0.0, float(y) / height)):.6f}")
        lines.append("0 " + " ".join(coords))
    return "\n".join(lines), len(lines)


def load_semantic_candidates(
    entry: dict[str, Any],
    config_dir: Path,
    min_area: int,
    epsilon_ratio: float,
) -> tuple[list[Candidate], Counter[str]]:
    source = str(entry["name"])
    source_path = resolve_from(config_dir, str(entry["path"]))
    root = locate_semantic_root(source_path)
    keep_names = {normalize_name(value) for value in entry.get("keep_classes", [])}
    candidates: list[Candidate] = []
    stats: Counter[str] = Counter()
    for split, split_dir in semantic_split_dirs(root).items():
        csv_candidates = [split_dir / "_classes.csv", root / "_classes.csv"]
        csv_path = next((path for path in csv_candidates if path.is_file()), None)
        if csv_path is None:
            nested = sorted(split_dir.rglob("_classes.csv"))
            csv_path = nested[0] if nested else None
        if csv_path is None:
            raise FileNotFoundError(f"{source}: _classes.csv missing for {split_dir}")
        classes = parse_classes_csv(csv_path)
        keep_ids = {class_id for class_id, name in classes.items() if normalize_name(name) in keep_names}
        if not keep_ids:
            raise ValueError(f"{source}: water class not found in {csv_path}: {classes}")
        for image_path, mask_path in pair_semantic_files(split_dir):
            source_file = image_path.relative_to(root).as_posix()
            mask = read_mask(mask_path)
            width, height = image_size_after_exif(image_path)
            if (mask.shape[1], mask.shape[0]) != (width, height):
                raise ValueError(
                    f"image/mask dimensions differ: {image_path} is {width}x{height}, "
                    f"{mask_path} is {mask.shape[1]}x{mask.shape[0]}"
                )
            binary = np.isin(mask, list(keep_ids))
            label_text, polygons = mask_to_yolo(binary, min_area, epsilon_ratio)
            stats["images_seen"] += 1
            stats["target_polygons"] += polygons
            if not polygons:
                stats["confirmed_negative_images"] += 1
            candidates.append(
                Candidate(
                    source=source,
                    kind="semantic_mask",
                    image_path=image_path,
                    source_file=source_file,
                    input_split=split,
                    label_text=label_text,
                    polygons=polygons,
                    normalized_image=True,
                    force_split=configured_force_split(entry, source_file),
                )
            )
    stats["candidates"] = len(candidates)
    return candidates, stats


def find_binary_pair_dirs(entry: dict[str, Any], config_dir: Path) -> tuple[Path, Path, Path]:
    root = resolve_from(config_dir, str(entry["path"]))
    images_dir = root / str(entry.get("images_dir", "JPEGImages"))
    masks_dir = root / str(entry.get("masks_dir", "SegmentationClass"))
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError(f"binary-mask folders missing: images={images_dir}, masks={masks_dir}")
    return root, images_dir, masks_dir


def load_binary_candidates(
    entry: dict[str, Any],
    config_dir: Path,
    min_area: int,
    epsilon_ratio: float,
) -> tuple[list[Candidate], Counter[str]]:
    source = str(entry["name"])
    root, images_dir, masks_dir = find_binary_pair_dirs(entry, config_dir)
    candidates: list[Candidate] = []
    stats: Counter[str] = Counter()
    for image_path in iter_images(images_dir):
        relative = image_path.relative_to(images_dir)
        source_file = image_path.relative_to(root).as_posix()
        mask_path = (masks_dir / relative).with_suffix(".png")
        if not mask_path.is_file():
            raise FileNotFoundError(f"missing binary mask: {mask_path}")
        mask = read_binary_mask(mask_path, entry)
        width, height = image_size_after_exif(image_path)
        if (mask.shape[1], mask.shape[0]) != (width, height):
            raise ValueError(
                f"image/mask dimensions differ after EXIF normalization: {image_path} is "
                f"{width}x{height}, {mask_path} is {mask.shape[1]}x{mask.shape[0]}"
            )
        label_text, polygons = mask_to_yolo(mask, min_area, epsilon_ratio)
        stats["images_seen"] += 1
        stats["target_polygons"] += polygons
        if not polygons:
            stats["confirmed_negative_images"] += 1
        candidates.append(
            Candidate(
                source=source,
                kind="binary_mask",
                image_path=image_path,
                source_file=source_file,
                input_split="unsplit",
                label_text=label_text,
                polygons=polygons,
                normalized_image=True,
                force_split=configured_force_split(entry, source_file),
            )
        )
    stats["candidates"] = len(candidates)
    return candidates, stats


def canonical_image(path: Path, normalize_exif: bool) -> tuple[Image.Image, str]:
    with Image.open(path) as source:
        orientation = source.getexif().get(274, 1)
        if not normalize_exif and orientation not in {None, 1}:
            raise ValueError(
                f"YOLO image has EXIF orientation={orientation}: {path}. "
                "Re-export it with Auto-Orient because polygon coordinates cannot be "
                "safely rotated without knowing the annotation coordinate convention."
            )
        prepared = ImageOps.exif_transpose(source) if normalize_exif else source
        image = prepared.convert("RGB")
        image.load()
    digest = hashlib.sha256()
    digest.update(f"{image.width}x{image.height}:RGB:".encode("ascii"))
    digest.update(image.tobytes())
    return image, digest.hexdigest()


def choose_hash_split(key: str, ratios: dict[str, float], seed: int) -> str:
    train = float(ratios.get("train", 0.82))
    val = float(ratios.get("val", 0.10))
    test = float(ratios.get("test", 0.08))
    total = train + val + test
    if total <= 0:
        raise ValueError("split ratios must sum to a positive number")
    train, val = train / total, val / total
    value = int(hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()[:16], 16) / 2**64
    if value < train:
        return "train"
    if value < train + val:
        return "val"
    return "test"


def output_split(candidate: Candidate, pixel_hash: str, config: dict[str, Any]) -> str:
    if candidate.force_split:
        return candidate.force_split
    mode = str(config.get("split_mode", "vendor")).casefold()
    if mode == "vendor" and candidate.input_split in SPLITS:
        return candidate.input_split
    if mode not in {"vendor", "hash"}:
        raise ValueError(f"unknown split_mode: {mode}")
    return choose_hash_split(
        pixel_hash,
        config.get("split_ratios") or {},
        int(config.get("seed", 20260804)),
    )


def write_dataset(
    candidates: list[Candidate],
    output_dir: Path,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    for split in SPLITS:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    (output_dir / "manifests").mkdir(parents=True, exist_ok=True)

    # Keep validation/test copies when an exact duplicate appears in multiple vendor splits.
    priority = {"test": 0, "val": 1, "train": 2, "unsplit": 3}
    ordered = sorted(candidates, key=lambda c: (priority.get(c.input_split, 4), c.source, c.source_file))
    conflict_policy = str(config.get("duplicate_conflict_policy", "error")).strip().casefold()
    if conflict_policy not in {"error", "drop_all"}:
        raise ValueError("duplicate_conflict_policy must be 'error' or 'drop_all'")
    seen: dict[str, Materialized] = {}
    conflicted: dict[str, Materialized] = {}
    manifest: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for index, candidate in enumerate(ordered, start=1):
        image, pixel_hash = canonical_image(
            candidate.image_path, normalize_exif=candidate.normalized_image
        )
        split = output_split(candidate, pixel_hash, config)
        output_stem = f"{safe_slug(candidate.source)}__{pixel_hash[:20]}"
        materialized = Materialized(candidate, pixel_hash, split, output_stem)
        if pixel_hash in conflicted:
            representative = conflicted[pixel_hash]
            conflict = (
                representative.candidate.label_text.strip() != candidate.label_text.strip()
            )
            duplicates.append(
                {
                    "pixel_sha256": pixel_hash,
                    "kept_source": representative.candidate.source,
                    "kept_file": representative.candidate.source_file,
                    "kept_split": representative.split,
                    "dropped_source": candidate.source,
                    "dropped_file": candidate.source_file,
                    "dropped_input_split": candidate.input_split,
                    "label_conflict": int(conflict),
                    "resolution": "dropped_all",
                }
            )
            stats["exact_duplicates_dropped"] += 1
            stats["duplicate_label_conflicts"] += int(conflict)
            continue
        if pixel_hash in seen:
            kept = seen[pixel_hash]
            conflict = kept.candidate.label_text.strip() != candidate.label_text.strip()
            resolution = "kept_first"
            if conflict:
                resolution = "dropped_all" if conflict_policy == "drop_all" else "unresolved"
            duplicates.append(
                {
                    "pixel_sha256": pixel_hash,
                    "kept_source": kept.candidate.source,
                    "kept_file": kept.candidate.source_file,
                    "kept_split": kept.split,
                    "dropped_source": candidate.source,
                    "dropped_file": candidate.source_file,
                    "dropped_input_split": candidate.input_split,
                    "label_conflict": int(conflict),
                    "resolution": resolution,
                }
            )
            stats["exact_duplicates_dropped"] += 1
            stats["duplicate_label_conflicts"] += int(conflict)
            if conflict and conflict_policy == "drop_all":
                kept_image = output_dir / "images" / kept.split / f"{kept.output_stem}.jpg"
                kept_label = output_dir / "labels" / kept.split / f"{kept.output_stem}.txt"
                kept_image.unlink()
                kept_label.unlink()
                seen.pop(pixel_hash)
                conflicted[pixel_hash] = kept
                manifest = [row for row in manifest if row["pixel_sha256"] != pixel_hash]
                stats["exact_duplicates_dropped"] += 1
                stats["duplicate_conflict_groups_dropped"] += 1
                stats["images_written"] -= 1
                stats[f"split_{kept.split}"] -= 1
                stats["positive_images"] -= int(kept.candidate.polygons > 0)
                stats["negative_images"] -= int(kept.candidate.polygons == 0)
                stats["polygons"] -= kept.candidate.polygons
            elif conflict:
                stats["unresolved_duplicate_label_conflicts"] += 1
            continue

        image_path = output_dir / "images" / split / f"{output_stem}.jpg"
        label_path = output_dir / "labels" / split / f"{output_stem}.txt"
        image.save(image_path, format="JPEG", quality=95, subsampling=0)
        label_path.write_text(
            (candidate.label_text.strip() + "\n") if candidate.label_text.strip() else "",
            encoding="utf-8",
        )
        seen[pixel_hash] = materialized
        stats["images_written"] += 1
        stats[f"split_{split}"] += 1
        stats["positive_images"] += int(candidate.polygons > 0)
        stats["negative_images"] += int(candidate.polygons == 0)
        stats["polygons"] += candidate.polygons
        manifest.append(
            {
                "source": candidate.source,
                "source_kind": candidate.kind,
                "source_file": candidate.source_file,
                "input_split": candidate.input_split,
                "output_split": split,
                "output_image": image_path.relative_to(output_dir).as_posix(),
                "output_label": label_path.relative_to(output_dir).as_posix(),
                "polygons": candidate.polygons,
                "is_negative": int(candidate.polygons == 0),
                "pixel_sha256": pixel_hash,
            }
        )
        if index % 500 == 0:
            print(f"materialized {index}/{len(ordered)} candidates")
    return manifest, duplicates, stats


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(
    output_dir: Path,
    target_class: str,
    manifest: list[dict[str, Any]],
    duplicates: list[dict[str, Any]],
    source_stats: dict[str, Counter[str]],
    total_stats: Counter[str],
) -> None:
    lines = [
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        f"  0: {target_class}",
        "",
    ]
    (output_dir / "data.yaml").write_text("\n".join(lines), encoding="utf-8")
    write_csv(
        output_dir / "manifests" / "samples.csv",
        manifest,
        [
            "source",
            "source_kind",
            "source_file",
            "input_split",
            "output_split",
            "output_image",
            "output_label",
            "polygons",
            "is_negative",
            "pixel_sha256",
        ],
    )
    write_csv(
        output_dir / "manifests" / "duplicates.csv",
        duplicates,
        [
            "pixel_sha256",
            "kept_source",
            "kept_file",
            "kept_split",
            "dropped_source",
            "dropped_file",
            "dropped_input_split",
            "label_conflict",
            "resolution",
        ],
    )
    stats_json = {
        "total": dict(sorted(total_stats.items())),
        "sources": {name: dict(sorted(stats.items())) for name, stats in source_stats.items()},
    }
    (output_dir / "manifests" / "stats.json").write_text(
        json.dumps(stats_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = build_parser().parse_args()
    config_path = Path(args.config).resolve()
    config = read_config(config_path)
    config_dir = config_path.parent
    output_dir = resolve_from(config_dir, args.output or str(config.get("output_dir", "prepared/flood_water_v1")))
    ensure_safe_output(output_dir)
    if output_dir.exists():
        if not args.clean:
            raise SystemExit(f"output exists; pass --clean to replace it: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    min_area = int(config.get("min_component_area_px", 32))
    epsilon_ratio = float(config.get("simplify_epsilon_ratio", 0.0015))
    all_candidates: list[Candidate] = []
    source_stats: dict[str, Counter[str]] = {}
    loaded_sources = 0

    for entry in config.get("sources") or []:
        name = str(entry.get("name", "unnamed"))
        source_path = resolve_from(config_dir, str(entry.get("path", "")))
        required = bool(entry.get("required", False))
        if not source_path.exists():
            if required:
                raise SystemExit(f"required source is missing: {name}: {source_path}")
            print(f"skip optional source {name}: {source_path}")
            continue
        kind = str(entry.get("type", "")).casefold()
        print(f"loading {name} ({kind}) from {source_path}")
        try:
            if kind == "yolo_seg":
                candidates, stats = load_yolo_candidates(entry, config_dir)
            elif kind == "semantic_mask":
                candidates, stats = load_semantic_candidates(
                    entry, config_dir, min_area, epsilon_ratio
                )
            elif kind == "binary_mask":
                candidates, stats = load_binary_candidates(
                    entry, config_dir, min_area, epsilon_ratio
                )
            else:
                raise ValueError(f"unsupported source type: {kind!r}")
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"failed to load source {name}: {exc}") from exc
        print(f"  candidates: {len(candidates)}, polygons: {stats['target_polygons']}")
        all_candidates.extend(candidates)
        source_stats[name] = stats
        loaded_sources += 1

    if not loaded_sources or not all_candidates:
        raise SystemExit("no usable labeled samples were loaded")

    manifest, duplicates, total_stats = write_dataset(all_candidates, output_dir, config)
    write_metadata(
        output_dir,
        str(config.get("target_class", "flood_water")),
        manifest,
        duplicates,
        source_stats,
        total_stats,
    )
    print(f"prepared dataset: {output_dir}")
    for key, value in sorted(total_stats.items()):
        print(f"  {key}: {value}")
    if total_stats["unresolved_duplicate_label_conflicts"]:
        raise SystemExit(
            "FAILED: exact duplicate images have different labels. "
            "Resolve manifests/duplicates.csv before validating or training."
        )
    print("Next: python validate_dataset.py --dataset prepared/flood_water_v1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
