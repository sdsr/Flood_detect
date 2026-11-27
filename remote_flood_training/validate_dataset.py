from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a prepared one-class YOLO segmentation dataset.")
    parser.add_argument("--dataset", default=str(ROOT / "prepared" / "flood_water_v1"))
    parser.add_argument("--preview-count", type=int, default=36)
    parser.add_argument("--no-previews", action="store_true")
    parser.add_argument(
        "--near-duplicate-distance",
        type=int,
        default=3,
        help="dHash Hamming distance for cross-split near-duplicate reporting; 0 disables it.",
    )
    parser.add_argument("--fail-on-near-duplicates", action="store_true")
    return parser


def parse_polygon(path: Path) -> list[list[tuple[float, float]]]:
    polygons: list[list[tuple[float, float]]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = raw.strip().split()
        if not parts:
            continue
        if len(parts) < 7 or (len(parts) - 1) % 2:
            raise ValueError(f"invalid polygon field count: {path}:{line_number}")
        if parts[0] != "0":
            raise ValueError(f"non-zero class id found: {path}:{line_number}: {parts[0]}")
        try:
            coords = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"non-numeric coordinate: {path}:{line_number}") from exc
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coords):
            raise ValueError(f"coordinate outside [0,1]: {path}:{line_number}")
        polygons.append(list(zip(coords[0::2], coords[1::2])))
    return polygons


def pixel_hash(path: Path) -> str:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unreadable image: {path}")
    digest = hashlib.sha256()
    digest.update(f"{image.shape[1]}x{image.shape[0]}:BGR:".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def difference_hash(path: Path) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"unreadable image: {path}")
    resized = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (resized[:, 1:] > resized[:, :-1]).reshape(-1)
    value = 0
    for index, bit in enumerate(bits):
        value |= int(bool(bit)) << index
    return value


def find_cross_split_near_duplicates(
    items: list[tuple[str, str, int]],
    threshold: int,
    row_limit: int = 20000,
) -> tuple[list[dict[str, object]], int]:
    if threshold <= 0:
        return [], 0
    if threshold > 3:
        raise ValueError("near-duplicate distance must be between 0 and 3")
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    rows: list[dict[str, object]] = []
    total = 0
    for index, (path, split, value) in enumerate(items):
        possible: set[int] = set()
        for segment in range(4):
            chunk = (value >> (segment * 16)) & 0xFFFF
            possible.update(buckets[(segment, chunk)])
        for other_index in possible:
            other_path, other_split, other_value = items[other_index]
            if other_split == split:
                continue
            distance = (value ^ other_value).bit_count()
            if distance > threshold:
                continue
            total += 1
            if len(rows) < row_limit:
                rows.append(
                    {
                        "image_a": other_path,
                        "split_a": other_split,
                        "image_b": path,
                        "split_b": split,
                        "dhash_distance": distance,
                    }
                )
        for segment in range(4):
            chunk = (value >> (segment * 16)) & 0xFFFF
            buckets[(segment, chunk)].append(index)
    return rows, total


def read_manifest(dataset: Path) -> dict[str, dict[str, str]]:
    path = dataset / "manifests" / "samples.csv"
    if not path.is_file():
        return {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return {row["output_image"]: row for row in rows}


def dataset_fingerprint(dataset: Path, samples: list[tuple[str, Path, Path, int]]) -> str:
    digest = hashlib.sha256()
    data_yaml = dataset / "data.yaml"
    digest.update(data_yaml.read_bytes())
    for _, image_path, label_path, _ in sorted(
        samples, key=lambda item: item[1].relative_to(dataset).as_posix()
    ):
        image_relative = image_path.relative_to(dataset).as_posix()
        label_relative = label_path.relative_to(dataset).as_posix()
        digest.update(image_relative.encode("utf-8"))
        digest.update(str(image_path.stat().st_size).encode("ascii"))
        digest.update(label_relative.encode("utf-8"))
        digest.update(label_path.read_bytes())
    return digest.hexdigest().upper()


def draw_preview(image_path: Path, label_path: Path, output_path: Path, caption: str) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unreadable image: {image_path}")
    height, width = image.shape[:2]
    overlay = image.copy()
    for polygon in parse_polygon(label_path):
        points = [
            [round(min(1.0, max(0.0, x)) * (width - 1)), round(min(1.0, max(0.0, y)) * (height - 1))]
            for x, y in polygon
        ]
        contour = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [contour], (255, 128, 0))
        cv2.polylines(image, [contour], True, (255, 255, 255), 2, cv2.LINE_AA)
    image = cv2.addWeighted(overlay, 0.35, image, 0.65, 0)
    cv2.rectangle(image, (0, 0), (width, 34), (0, 0, 0), -1)
    cv2.putText(image, caption[:120], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise ValueError(f"failed to write preview: {output_path}")


def make_previews(
    dataset: Path,
    samples: list[tuple[str, Path, Path, int]],
    manifest: dict[str, dict[str, str]],
    count: int,
) -> None:
    preview_dir = dataset / "previews"
    if preview_dir.exists():
        shutil.rmtree(preview_dir)
    preview_dir.mkdir(parents=True)
    positive = [sample for sample in samples if sample[3] > 0]
    if not positive or count <= 0:
        return
    by_source: dict[str, list[tuple[str, Path, Path, int]]] = defaultdict(list)
    for sample in positive:
        relative = sample[1].relative_to(dataset).as_posix()
        source = manifest.get(relative, {}).get("source", "unknown")
        by_source[source].append(sample)
    rng = random.Random(20260804)
    selected: list[tuple[str, Path, Path, int]] = []
    sources = sorted(by_source)
    while len(selected) < min(count, len(positive)):
        added = False
        for source in sources:
            choices = by_source[source]
            remaining = [item for item in choices if item not in selected]
            if not remaining:
                continue
            selected.append(rng.choice(remaining))
            added = True
            if len(selected) >= min(count, len(positive)):
                break
        if not added:
            break
    for index, (split, image_path, label_path, polygons) in enumerate(selected, start=1):
        relative = image_path.relative_to(dataset).as_posix()
        row = manifest.get(relative, {})
        source = row.get("source", "unknown")
        caption = f"{source} | {split} | polygons={polygons} | {image_path.name}"
        draw_preview(image_path, label_path, preview_dir / f"{index:03d}_{source}_{split}.jpg", caption)


def main() -> int:
    args = build_parser().parse_args()
    dataset = Path(args.dataset).resolve()
    data_yaml = dataset / "data.yaml"
    if not data_yaml.is_file():
        raise SystemExit(f"data.yaml not found: {data_yaml}")
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if data.get("path"):
        raise SystemExit("data.yaml must not contain an absolute/path-specific 'path' entry")
    names = data.get("names")
    valid_name = names == {0: "flood_water"} or names == {"0": "flood_water"} or names == ["flood_water"]
    if not valid_name:
        raise SystemExit(f"expected exactly one class 0=flood_water, got: {names!r}")

    errors: list[str] = []
    stats: Counter[str] = Counter()
    samples: list[tuple[str, Path, Path, int]] = []
    dhash_items: list[tuple[str, str, int]] = []
    hashes: dict[str, str] = {}
    manifest = read_manifest(dataset)

    for split in SPLITS:
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            errors.append(f"missing split directories: {split}")
            continue
        images = sorted(p for p in image_dir.iterdir() if p.suffix.casefold() in IMAGE_SUFFIXES)
        labels = sorted(label_dir.glob("*.txt"))
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        for stem in sorted(image_stems - label_stems):
            errors.append(f"image has no label: {split}/{stem}")
        for stem in sorted(label_stems - image_stems):
            errors.append(f"label has no image: {split}/{stem}")
        stats[f"{split}_images"] = len(images)
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                continue
            try:
                polygons = parse_polygon(label_path)
                digest = pixel_hash(image_path)
                perceptual = difference_hash(image_path)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if digest in hashes:
                errors.append(
                    f"duplicate pixels across prepared samples: {hashes[digest]} and "
                    f"{image_path.relative_to(dataset).as_posix()}"
                )
            else:
                hashes[digest] = image_path.relative_to(dataset).as_posix()
            stats["images"] += 1
            stats["polygons"] += len(polygons)
            stats["positive_images"] += int(bool(polygons))
            stats["negative_images"] += int(not polygons)
            samples.append((split, image_path, label_path, len(polygons)))
            dhash_items.append((image_path.relative_to(dataset).as_posix(), split, perceptual))

    if manifest and len(manifest) != stats["images"]:
        errors.append(f"manifest has {len(manifest)} rows but dataset has {stats['images']} images")
    for sample in samples:
        relative = sample[1].relative_to(dataset).as_posix()
        if manifest and relative not in manifest:
            errors.append(f"manifest row missing for: {relative}")

    duplicates_path = dataset / "manifests" / "duplicates.csv"
    duplicate_label_conflicts = 0
    if duplicates_path.is_file():
        with duplicates_path.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                conflict = int(row.get("label_conflict", "0") or 0)
                resolved = row.get("resolution", "").strip().casefold() == "dropped_all"
                duplicate_label_conflicts += int(conflict and not resolved)
    if duplicate_label_conflicts:
        errors.append(
            f"{duplicate_label_conflicts} exact duplicate image(s) have conflicting labels; "
            f"see {duplicates_path}"
        )

    try:
        near_rows, near_total = find_cross_split_near_duplicates(
            dhash_items, args.near_duplicate_distance
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    near_path = dataset / "manifests" / "near_duplicate_cross_split.csv"
    near_path.parent.mkdir(parents=True, exist_ok=True)
    with near_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_a", "split_a", "image_b", "split_b", "dhash_distance"],
        )
        writer.writeheader()
        writer.writerows(near_rows)
    if near_total and args.fail_on_near_duplicates:
        errors.append(
            f"found {near_total} possible near-duplicate pair(s) across train/val/test; "
            f"see {near_path}"
        )
    fingerprint = dataset_fingerprint(dataset, samples)
    report = {
        "ok": not errors,
        "dataset_fingerprint": fingerprint,
        "stats": dict(sorted(stats.items())),
        "near_duplicate_cross_split": near_total,
        "near_duplicate_rows_saved": len(near_rows),
        "errors": errors,
    }
    (dataset / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if errors:
        print(f"FAILED: {len(errors)} validation error(s)")
        for error in errors[:50]:
            print(f"  - {error}")
        if len(errors) > 50:
            print(f"  ... {len(errors) - 50} more; see validation_report.json")
        return 2

    if not args.no_previews:
        make_previews(dataset, samples, manifest, args.preview_count)
    print("dataset validation passed")
    for key, value in sorted(stats.items()):
        print(f"  {key}: {value}")
    if not stats["val_images"]:
        print("WARNING: validation split is empty")
    if not stats["test_images"]:
        print("WARNING: test split is empty")
    if not stats["negative_images"]:
        print("WARNING: no verified dry/negative images are present")
    if near_total:
        print(
            f"WARNING: {near_total} possible near-duplicate pair(s) cross dataset splits; "
            f"review {near_path}"
        )
    print(f"report: {dataset / 'validation_report.json'}")
    print(f"dataset fingerprint: {fingerprint}")
    print(f"previews: {dataset / 'previews'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
