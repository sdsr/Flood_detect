from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import shutil
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {
    0: "water",
    1: "muddy_water",
}
CLASS_COLORS = {
    0: "#16d9e8",
    1: "#ffae00",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Browser-based YOLO segmentation labeler.")
    parser.add_argument("--dataset", default="datasets/yeongildae_manual_5s")
    parser.add_argument(
        "--save-dataset",
        default=None,
        help="Optional separate dataset folder where images, labels, and data.yaml are written.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log-file", default=None, help="Optional file for background server logs.")
    return parser


class LabelStore:
    def __init__(self, dataset_dir: Path, save_dataset_dir: Path | None = None) -> None:
        self.source_dataset_dir = dataset_dir.resolve()
        self.source_image_dir = self.source_dataset_dir / "images"
        self.source_label_dir = self.source_dataset_dir / "labels"
        if not self.source_image_dir.exists():
            raise FileNotFoundError(f"image dir not found: {self.source_image_dir}")
        self.source_label_dir.mkdir(parents=True, exist_ok=True)
        self.images = sorted(
            path for path in self.source_image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not self.images:
            raise FileNotFoundError(f"no images found in: {self.source_image_dir}")
        self._shape_cache: dict[str, tuple[int, int]] = {}
        self.save_dataset_dir = self.source_dataset_dir
        self.image_dir = self.source_image_dir
        self.label_dir = self.source_label_dir
        self.preview_dir = self.source_dataset_dir / "previews"
        self.set_save_dataset(
            save_dataset_dir or self.source_dataset_dir,
            copy_existing_labels=save_dataset_dir is not None,
        )

    def ensure_empty_label_files(self) -> None:
        for image_path in self.images:
            label_path = self.label_path_for(image_path)
            if not label_path.exists():
                label_path.write_text("", encoding="utf-8")

    def write_data_yaml(self) -> None:
        yaml_path = self.save_dataset_dir / "data.yaml"
        path_text = str(self.save_dataset_dir.resolve()).replace("\\", "/")
        yaml_path.write_text(
            "\n".join(
                [
                    f"path: {path_text}",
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

    def set_save_dataset(self, save_dataset_dir: Path, copy_existing_labels: bool = True) -> dict:
        save_dataset_dir = resolve_user_path(save_dataset_dir)
        previous_label_dir = self.label_dir
        image_dir = save_dataset_dir / "images"
        label_dir = save_dataset_dir / "labels"
        preview_dir = save_dataset_dir / "previews"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        preview_dir.mkdir(parents=True, exist_ok=True)
        self.copy_source_images_to(image_dir)
        if copy_existing_labels:
            self.copy_existing_labels_to(previous_label_dir, label_dir)
        self.ensure_empty_label_files_in(label_dir)
        self.write_data_yaml_to(save_dataset_dir)
        self.save_dataset_dir = save_dataset_dir
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.preview_dir = preview_dir
        return self.save_target()

    def copy_source_images(self) -> None:
        self.copy_source_images_to(self.image_dir)

    def copy_source_images_to(self, image_dir: Path) -> None:
        for image_path in self.images:
            target = image_dir / image_path.name
            if target.exists():
                continue
            shutil.copy2(image_path, target)

    def copy_existing_labels(self, previous_label_dir: Path) -> None:
        self.copy_existing_labels_to(previous_label_dir, self.label_dir)

    def copy_existing_labels_to(self, previous_label_dir: Path, label_dir: Path) -> None:
        for image_path in self.images:
            target = label_dir / f"{image_path.stem}.txt"
            if target.exists():
                continue
            source = previous_label_dir / target.name
            if source.exists():
                shutil.copy2(source, target)

    def ensure_empty_label_files_in(self, label_dir: Path) -> None:
        for image_path in self.images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                label_path.write_text("", encoding="utf-8")

    def write_data_yaml_to(self, save_dataset_dir: Path) -> None:
        yaml_path = save_dataset_dir / "data.yaml"
        path_text = str(save_dataset_dir.resolve()).replace("\\", "/")
        yaml_path.write_text(
            "\n".join(
                [
                    f"path: {path_text}",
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

    def save_target(self) -> dict:
        return {
            "source_dataset": str(self.source_dataset_dir),
            "save_dataset": str(self.save_dataset_dir.resolve()),
            "image_dir": str(self.image_dir.resolve()),
            "label_dir": str(self.label_dir.resolve()),
            "preview_dir": str(self.preview_dir.resolve()),
        }

    def label_path_for(self, image_path: Path) -> Path:
        return self.label_dir / f"{image_path.stem}.txt"

    def get_image(self, index: int) -> Path:
        return self.images[self.clamp_index(index)]

    def clamp_index(self, index: int) -> int:
        return max(0, min(len(self.images) - 1, index))

    def image_shape(self, image_path: Path) -> tuple[int, int]:
        key = image_path.name
        if key in self._shape_cache:
            return self._shape_cache[key]
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"failed to read image: {image_path}")
        height, width = frame.shape[:2]
        self._shape_cache[key] = (width, height)
        return width, height

    def read_labels(self, index: int) -> dict:
        image_path = self.get_image(index)
        label_path = self.label_path_for(image_path)
        width, height = self.image_shape(image_path)
        labels = []
        if label_path.exists():
            for raw in label_path.read_text(encoding="utf-8").splitlines():
                parts = raw.strip().split()
                if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                    continue
                try:
                    class_id = int(float(parts[0]))
                    coords = [float(part) for part in parts[1:]]
                except ValueError:
                    continue
                points = []
                for x_norm, y_norm in zip(coords[0::2], coords[1::2]):
                    points.append(
                        [
                            max(0.0, min(1.0, x_norm)),
                            max(0.0, min(1.0, y_norm)),
                        ]
                    )
                if len(points) >= 3:
                    labels.append({"class_id": class_id, "points": points})
        return {
            "index": self.clamp_index(index),
            "count": len(self.images),
            "name": image_path.name,
            "width": width,
            "height": height,
            "classes": [
                {"id": idx, "name": name, "color": CLASS_COLORS[idx]}
                for idx, name in CLASS_NAMES.items()
            ],
            "labels": labels,
            "labeled_count": self.labeled_count(),
            "save_target": self.save_target(),
        }

    def write_labels(self, index: int, labels: list[dict], mask_png: str | None = None) -> dict:
        image_path = self.get_image(index)
        if mask_png:
            labels = self.labels_from_mask_png(image_path, mask_png)
        self.write_labels_for_image(image_path, labels)
        return self.read_labels(index)

    def labels_from_mask_png(self, image_path: Path, mask_png: str) -> list[dict]:
        width, height = self.image_shape(image_path)
        class_masks = self.class_masks_from_mask_png(image_path, mask_png)
        labels: list[dict] = []
        for class_id, class_mask in class_masks.items():
            labels.extend(mask_to_label_dicts(class_mask, class_id, width, height, preserve_mask=True))
        return labels

    def class_masks_from_mask_png(self, image_path: Path, mask_png: str) -> dict[int, np.ndarray]:
        width, height = self.image_shape(image_path)
        encoded = mask_png.split(",", 1)[1] if "," in mask_png else mask_png
        raw = base64.b64decode(encoded)
        buffer = np.frombuffer(raw, dtype=np.uint8)
        mask_image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
        if mask_image is None:
            raise ValueError("failed to decode brush mask")
        if mask_image.shape[:2] != (height, width):
            mask_image = cv2.resize(mask_image, (width, height), interpolation=cv2.INTER_NEAREST)
        if mask_image.ndim == 2:
            alpha = mask_image
            red = mask_image
            green = np.zeros_like(mask_image)
        else:
            if mask_image.shape[2] == 4:
                blue, green, red, alpha = cv2.split(mask_image)
            else:
                blue, green, red = cv2.split(mask_image[:, :, :3])
                alpha = np.maximum.reduce([blue, green, red])

        painted = alpha > 12
        class_masks = {
            0: ((red >= green) & painted).astype(np.uint8) * 255,
            1: ((green > red) & painted).astype(np.uint8) * 255,
        }
        return class_masks

    def write_labels_for_image(self, image_path: Path, labels: list[dict]) -> None:
        label_path = self.label_path_for(image_path)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for label in labels:
            try:
                class_id = int(label.get("class_id", 1))
            except (TypeError, ValueError):
                class_id = 1
            if class_id not in CLASS_NAMES:
                continue
            points = label.get("points") or []
            cleaned = []
            for point in points:
                if not isinstance(point, list | tuple) or len(point) != 2:
                    continue
                try:
                    x = max(0.0, min(1.0, float(point[0])))
                    y = max(0.0, min(1.0, float(point[1])))
                except (TypeError, ValueError):
                    continue
                cleaned.append((x, y))
            if len(cleaned) < 3:
                continue
            flattened = " ".join(f"{value:.6f}" for point in cleaned for value in point)
            lines.append(f"{class_id} {flattened}")
        label_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        self.write_preview_for_image(image_path)

    def write_preview_for_image(self, image_path: Path) -> None:
        label_path = self.label_path_for(image_path)
        preview_path = self.preview_dir / f"{image_path.stem}_labels.jpg"
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        render_label_preview(image_path, label_path, preview_path)

    def refine_label(self, index: int, label: dict, mode: str = "color") -> dict:
        image_path = self.get_image(index)
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"failed to read image: {image_path}")
        class_id = int(label.get("class_id", 1))
        width, height = self.image_shape(image_path)
        points = normalized_points_to_pixels(label.get("points") or [], width, height)
        refined = refine_rough_polygon(frame, class_id, points, mode)
        return {
            "labels": refined,
            "mode": mode,
        }

    def expand_scribble(self, index: int, mask_png: str, class_id: int, mode: str = "grabcut") -> dict:
        image_path = self.get_image(index)
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"failed to read image: {image_path}")
        if class_id not in CLASS_NAMES:
            class_id = 1
        width, height = self.image_shape(image_path)
        class_masks = self.class_masks_from_mask_png(image_path, mask_png)
        seed_mask = class_masks.get(class_id, np.zeros((height, width), dtype=np.uint8))
        if cv2.countNonZero(seed_mask) < 8:
            raise ValueError("draw a scribble on the target water area first")
        expanded = expand_scribble_mask(frame, seed_mask, mode, class_id)
        labels = mask_to_label_dicts(expanded, class_id, width, height)
        return {
            "labels": labels,
            "area": int(cv2.countNonZero(expanded)),
            "mode": mode,
        }

    def propagate_labels(
        self,
        index: int,
        labels: list[dict],
        radius: int,
        direction: str,
        overwrite: bool,
    ) -> dict:
        center = self.clamp_index(index)
        radius = max(1, min(120, int(radius)))
        if direction == "next":
            targets = range(center, min(len(self.images), center + radius + 1))
        elif direction == "prev":
            targets = range(max(0, center - radius), center + 1)
        else:
            targets = range(max(0, center - radius), min(len(self.images), center + radius + 1))

        changed = 0
        skipped = 0
        for target in targets:
            image_path = self.get_image(target)
            label_path = self.label_path_for(image_path)
            has_label = label_path.exists() and bool(label_path.read_text(encoding="utf-8").strip())
            if target != center and has_label and not overwrite:
                skipped += 1
                continue
            self.write_labels_for_image(image_path, labels)
            changed += 1
        stats = self.stats()
        stats["changed"] = changed
        stats["skipped"] = skipped
        return stats

    def labeled_count(self) -> int:
        count = 0
        for image_path in self.images:
            label_path = self.label_path_for(image_path)
            if label_path.exists() and label_path.read_text(encoding="utf-8").strip():
                count += 1
        return count

    def stats(self) -> dict:
        class_counts = {str(idx): 0 for idx in CLASS_NAMES}
        labeled = 0
        empty = 0
        for image_path in self.images:
            label_path = self.label_path_for(image_path)
            text = label_path.read_text(encoding="utf-8") if label_path.exists() else ""
            lines = [line for line in text.splitlines() if line.strip()]
            if lines:
                labeled += 1
            else:
                empty += 1
            for line in lines:
                class_id = line.split(maxsplit=1)[0]
                if class_id in class_counts:
                    class_counts[class_id] += 1
        return {
            "images": len(self.images),
            "labeled_images": labeled,
            "empty_images": empty,
            "polygons_by_class": class_counts,
            "dataset": str(self.save_dataset_dir.resolve()),
            "source_dataset": str(self.source_dataset_dir.resolve()),
            "save_dataset": str(self.save_dataset_dir.resolve()),
            "image_dir": str(self.image_dir.resolve()),
            "label_dir": str(self.label_dir.resolve()),
            "preview_dir": str(self.preview_dir.resolve()),
        }


def make_handler(store: LabelStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            try:
                if parsed.path == "/":
                    self.send_text(HTML_PAGE, "text/html; charset=utf-8")
                elif parsed.path == "/api/images":
                    self.send_json({"images": [path.name for path in store.images], "count": len(store.images)})
                elif parsed.path == "/api/labels":
                    self.send_json(store.read_labels(parse_index(query)))
                elif parsed.path == "/api/stats":
                    self.send_json(store.stats())
                elif parsed.path == "/api/save-target":
                    self.send_json(store.save_target())
                elif parsed.path == "/image":
                    image_path = store.get_image(parse_index(query))
                    self.send_file(image_path)
                else:
                    self.send_error(404, "not found")
            except Exception as exc:  # noqa: BLE001
                self.send_error(500, str(exc))

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if parsed.path not in {"/api/labels", "/api/refine", "/api/propagate", "/api/save-target", "/api/scribble"}:
                self.send_error(404, "not found")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                payload = json.loads(body or "{}")
                if parsed.path == "/api/labels":
                    self.send_json(
                        store.write_labels(
                            parse_index(query),
                            payload.get("labels") or [],
                            payload.get("mask_png"),
                        )
                    )
                elif parsed.path == "/api/save-target":
                    store.set_save_dataset(Path(str(payload.get("dataset") or "")))
                    self.send_json(store.read_labels(parse_index(query)))
                elif parsed.path == "/api/refine":
                    self.send_json(
                        store.refine_label(
                            parse_index(query),
                            payload.get("label") or {},
                            str(payload.get("mode") or "color"),
                        )
                    )
                elif parsed.path == "/api/scribble":
                    self.send_json(
                        store.expand_scribble(
                            parse_index(query),
                            payload.get("mask_png") or "",
                            int(payload.get("class_id", 1)),
                            str(payload.get("mode") or "grabcut"),
                        )
                    )
                else:
                    self.send_json(
                        store.propagate_labels(
                            parse_index(query),
                            payload.get("labels") or [],
                            int(payload.get("radius") or 6),
                            str(payload.get("direction") or "both"),
                            bool(payload.get("overwrite", True)),
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                self.send_json_error(str(exc), traceback.format_exc())

        def send_json(self, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def send_json_error(self, message: str, trace: str = "") -> None:
            payload = {"error": message, "trace": trace}
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def send_text(self, text: str, content_type: str) -> None:
            raw = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def send_file(self, path: Path) -> None:
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            raw = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return Handler


def parse_index(query: dict[str, list[str]]) -> int:
    try:
        return int(query.get("index", ["0"])[0])
    except ValueError:
        return 0


def resolve_user_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def normalized_points_to_pixels(points: list, width: int, height: int) -> np.ndarray:
    pixel_points = []
    for point in points:
        if not isinstance(point, list | tuple) or len(point) != 2:
            continue
        try:
            x = max(0.0, min(1.0, float(point[0])))
            y = max(0.0, min(1.0, float(point[1])))
        except (TypeError, ValueError):
            continue
        pixel_points.append((int(round(x * (width - 1))), int(round(y * (height - 1)))))
    return np.asarray(pixel_points, dtype=np.int32)


def refine_rough_polygon(
    frame: np.ndarray,
    class_id: int,
    points: np.ndarray,
    mode: str,
) -> list[dict]:
    if len(points) < 3:
        return []

    height, width = frame.shape[:2]
    rough_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(rough_mask, [points.reshape(-1, 1, 2)], 255)
    mode = mode.lower().strip()
    if mode == "color":
        refined_mask = color_refined_mask(frame, rough_mask, class_id)
        rough_area = max(1, cv2.countNonZero(rough_mask))
        refined_area = cv2.countNonZero(refined_mask)
        if refined_area < rough_area * 0.08:
            refined_mask = rough_mask
    else:
        refined_mask = rough_mask

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    labels = []
    min_area = max(300, int(cv2.countNonZero(rough_mask) * 0.02))
    for contour in contours[:5]:
        if cv2.contourArea(contour) < min_area:
            continue
        epsilon = max(2.0, 0.0025 * cv2.arcLength(contour, True))
        contour = cv2.approxPolyDP(contour, epsilon, True)
        contour = smooth_contour(contour, iterations=1)
        normalized = []
        for x, y in contour.reshape(-1, 2):
            normalized.append([float(np.clip(x / width, 0.0, 1.0)), float(np.clip(y / height, 0.0, 1.0))])
        if len(normalized) >= 3:
            labels.append({"class_id": class_id, "points": normalized})
    if labels:
        return labels
    return [{"class_id": class_id, "points": pixel_points_to_normalized(points, width, height)}]


def color_refined_mask(frame: np.ndarray, rough_mask: np.ndarray, class_id: int) -> np.ndarray:
    blurred = cv2.bilateralFilter(frame, 7, 45, 45)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    mean = cv2.blur(gray_f, (13, 13))
    mean_sq = cv2.blur(gray_f * gray_f, (13, 13))
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    lab_a = lab[:, :, 1]
    lab_b = lab[:, :, 2]

    reflective = (saturation <= 90) & (value >= 95) & (value <= 248) & (local_std <= 48)
    warm_smooth = (
        (hue >= 5)
        & (hue <= 58)
        & (saturation >= 8)
        & (saturation <= 225)
        & (value >= 40)
        & (value <= 245)
        & (local_std <= 55)
        & (lab_b >= 120)
    )
    brown_smooth = (
        (lab_b >= 126)
        & (lab_a >= 104)
        & (lab_a <= 165)
        & (value >= 35)
        & (value <= 245)
        & (local_std <= 58)
    )
    if class_id == 0:
        candidate = reflective
    else:
        candidate = reflective | warm_smooth | brown_smooth
    return cv2.bitwise_and(candidate.astype(np.uint8) * 255, rough_mask)


def expand_scribble_mask(frame: np.ndarray, seed_mask: np.ndarray, mode: str, class_id: int = 1) -> np.ndarray:
    height, width = frame.shape[:2]
    seed_mask = np.where(seed_mask > 127, 255, 0).astype(np.uint8)
    if cv2.countNonZero(seed_mask) == 0:
        return seed_mask

    profile = scribble_profile(mode)
    min_dim = min(height, width)
    near_radius = make_odd(max(profile["near_min"], int(min_dim * profile["near_frac"])))
    guard_radius = make_odd(max(profile["guard_min"], int(min_dim * profile["guard_frac"])))
    seed_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    near_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near_radius, near_radius))
    guard_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (guard_radius, guard_radius))

    sure_fg = cv2.dilate(seed_mask, seed_kernel, iterations=1)
    near_fg = cv2.dilate(seed_mask, near_kernel, iterations=1)
    guard = cv2.dilate(seed_mask, guard_kernel, iterations=1)

    blurred = cv2.bilateralFilter(frame, 7, 45, 45)
    mode = mode.lower().strip()
    color_like = color_similarity_mask(blurred, seed_mask, guard, class_id, profile)
    candidate = cv2.bitwise_or(color_like, sure_fg)

    if profile["grabcut"]:
        gc_mask = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
        gc_mask[guard > 0] = cv2.GC_PR_BGD
        gc_mask[near_fg > 0] = cv2.GC_PR_FGD
        gc_mask[sure_fg > 0] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(blurred, gc_mask, None, bgd_model, fgd_model, profile["grabcut_iter"], cv2.GC_INIT_WITH_MASK)
            grabcut = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            grabcut = near_fg.copy()
        candidate = cv2.bitwise_or(cv2.bitwise_and(grabcut, color_like), sure_fg)
        if cv2.countNonZero(candidate) < max(80, cv2.countNonZero(seed_mask) * 2):
            candidate = cv2.bitwise_or(color_like, cv2.bitwise_and(grabcut, near_fg))

    if mode == "color":
        candidate = cv2.bitwise_or(color_like, sure_fg)

    candidate = cv2.bitwise_and(candidate, guard)
    candidate = keep_components_touching_seed(candidate, seed_mask, min_area=220)
    close_size = make_odd(profile["close"])
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, close_kernel, iterations=profile["close_iter"])
    candidate = fill_small_holes(candidate, profile["hole_area"])
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, open_kernel, iterations=1)
    candidate = keep_components_touching_seed(candidate, seed_mask, min_area=220)
    return candidate


def scribble_profile(mode: str) -> dict[str, float | int | bool]:
    mode = mode.lower().strip()
    if mode in {"wide", "grabcut"}:
        return {
            "near_frac": 0.07,
            "near_min": 21,
            "guard_frac": 0.20,
            "guard_min": 55,
            "lab": 2.55,
            "texture": 58,
            "close": 9,
            "close_iter": 2,
            "hole_area": 6000,
            "grabcut": True,
            "grabcut_iter": 4,
        }
    if mode in {"normal", "medium"}:
        return {
            "near_frac": 0.045,
            "near_min": 17,
            "guard_frac": 0.145,
            "guard_min": 43,
            "lab": 2.15,
            "texture": 50,
            "close": 7,
            "close_iter": 1,
            "hole_area": 2800,
            "grabcut": True,
            "grabcut_iter": 3,
        }
    return {
        "near_frac": 0.025,
        "near_min": 11,
        "guard_frac": 0.09,
        "guard_min": 29,
        "lab": 1.75,
        "texture": 42,
        "close": 5,
        "close_iter": 1,
        "hole_area": 900,
        "grabcut": False,
        "grabcut_iter": 0,
    }


def color_similarity_mask(
    frame: np.ndarray,
    seed_mask: np.ndarray,
    guard_mask: np.ndarray,
    class_id: int,
    profile: dict[str, float | int | bool],
) -> np.ndarray:
    seed_pixels = frame[seed_mask > 0]
    if len(seed_pixels) < 8:
        return np.zeros(seed_mask.shape, dtype=np.uint8)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    seed_lab = lab[seed_mask > 0]
    center = np.median(seed_lab, axis=0)
    mad = np.median(np.abs(seed_lab - center), axis=0)
    lab_dist = np.sqrt(np.sum(((lab - center) / np.maximum(mad * 2.2, 9.0)) ** 2, axis=2))

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (13, 13))
    mean_sq = cv2.blur(gray * gray, (13, 13))
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))

    reflective = (saturation <= 95) & (value >= 65) & (value <= 250)
    muddy = (hue >= 4) & (hue <= 68) & (saturation <= 185) & (value >= 35) & (value <= 245)
    muddy_or_water = reflective if class_id == 0 else (reflective | muddy)
    smooth_surface = local_std <= float(profile["texture"])
    similar = (lab_dist <= float(profile["lab"])) & muddy_or_water & smooth_surface & (guard_mask > 0)
    return similar.astype(np.uint8) * 255


def keep_components_touching_seed(mask: np.ndarray, seed_mask: np.ndarray, min_area: int) -> np.ndarray:
    labels, stats = cv2.connectedComponentsWithStats(np.where(mask > 0, 255, 0).astype(np.uint8), 8)[1:3]
    seed_dilated = cv2.dilate(
        np.where(seed_mask > 0, 255, 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
        iterations=1,
    )
    kept = np.zeros_like(mask)
    for label_id in range(1, stats.shape[0]):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        component = labels == label_id
        if np.any(component & (seed_dilated > 0)):
            kept[component] = 255
    return kept


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    if cv2.countNonZero(mask) == 0:
        return mask
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def fill_small_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
    if cv2.countNonZero(mask) == 0 or max_area <= 0:
        return mask
    filled = fill_binary_holes(mask)
    holes = cv2.bitwise_and(filled, cv2.bitwise_not(mask))
    labels, stats = cv2.connectedComponentsWithStats(holes, 8)[1:3]
    kept = mask.copy()
    for label_id in range(1, stats.shape[0]):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area <= max_area:
            kept[labels == label_id] = 255
    return kept


def make_odd(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1


def smooth_contour(contour: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0 or len(contour) < 4:
        return contour
    points = contour.reshape(-1, 2).astype(np.float32)
    for _ in range(iterations):
        next_points = []
        for index, point in enumerate(points):
            neighbor = points[(index + 1) % len(points)]
            next_points.append(point * 0.75 + neighbor * 0.25)
            next_points.append(point * 0.25 + neighbor * 0.75)
        points = np.asarray(next_points, dtype=np.float32)
    return np.round(points).astype(np.int32).reshape(-1, 1, 2)


def pixel_points_to_normalized(points: np.ndarray, width: int, height: int) -> list[list[float]]:
    return [
        [float(np.clip(x / width, 0.0, 1.0)), float(np.clip(y / height, 0.0, 1.0))]
        for x, y in points.reshape(-1, 2)
    ]


def assert_no_mask_holes(mask: np.ndarray) -> None:
    binary = (mask > 127).astype(np.uint8) * 255
    _, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None and np.any(hierarchy[0, :, 3] >= 0):
        raise ValueError(
            "Brush mask has an enclosed hole, which YOLO polygons cannot store. "
            "Nothing was saved. Undo the erase or connect the erased region to "
            "the outside edge, then save again."
        )


def mask_to_label_dicts(
    mask: np.ndarray, class_id: int, width: int, height: int, *, preserve_mask: bool = False
) -> list[dict]:
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    if preserve_mask:
        # YOLO rows cannot represent interior rings. Validate before touching
        # saved labels, and do not silently smooth away hand-edited erasures.
        assert_no_mask_holes(mask)
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    labels = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if preserve_mask and (area <= 0 or len(contour) < 3):
            raise ValueError(
                "Brush mask contains a region too thin for a YOLO polygon. "
                "Nothing was saved. Widen or erase that region, then save again."
            )
        if not preserve_mask and area < 300:
            continue
        if not preserve_mask:
            epsilon = max(1.5, 0.0025 * cv2.arcLength(contour, True))
            contour = cv2.approxPolyDP(contour, epsilon, True)
        if len(contour) < 3:
            continue
        points = []
        for x, y in contour.reshape(-1, 2):
            points.append([float(np.clip(x / width, 0.0, 1.0)), float(np.clip(y / height, 0.0, 1.0))])
        if len(points) >= 3:
            labels.append({"class_id": class_id, "points": points})
    return labels


def render_label_preview(image_path: Path, label_path: Path, preview_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"failed to read image for preview: {image_path}")
    height, width = image.shape[:2]
    label_rows = read_preview_label_rows(label_path, width, height)

    overlay = image.copy()
    for class_id, points in label_rows:
        cv2.fillPoly(overlay, [points], preview_color_for_class(class_id))
    output = cv2.addWeighted(overlay, 0.35, image, 0.65, 0)

    for class_id, points in label_rows:
        color = preview_color_for_class(class_id)
        cv2.polylines(output, [points], True, color, 3, lineType=cv2.LINE_AA)
        draw_preview_label(output, CLASS_NAMES.get(class_id, str(class_id)), points, color)

    draw_preview_header(output, image_path.name, label_rows)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_path), output)


def read_preview_label_rows(label_path: Path, width: int, height: int) -> list[tuple[int, np.ndarray]]:
    if not label_path.exists():
        return []
    rows: list[tuple[int, np.ndarray]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 7 or len(parts[1:]) % 2:
            continue
        try:
            class_id = int(float(parts[0]))
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            continue
        points = []
        for x_norm, y_norm in zip(coords[0::2], coords[1::2]):
            x = int(round(max(0.0, min(1.0, x_norm)) * (width - 1)))
            y = int(round(max(0.0, min(1.0, y_norm)) * (height - 1)))
            points.append((x, y))
        if len(points) >= 3:
            rows.append((class_id, np.asarray(points, dtype=np.int32)))
    return rows


def preview_color_for_class(class_id: int) -> tuple[int, int, int]:
    if class_id == 0:
        return (255, 255, 0)
    if class_id == 1:
        return (0, 170, 255)
    hue = (class_id * 47) % 180
    hsv = np.array([[[hue, 190, 255]]], dtype=np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_preview_label(
    image: np.ndarray,
    text: str,
    points: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    x, y, _, _ = cv2.boundingRect(points)
    y = max(18, y)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 4
    x2 = min(image.shape[1] - 1, x + text_width + pad * 2)
    y1 = max(0, y - text_height - baseline - pad * 2)
    cv2.rectangle(image, (x, y1), (x2, y), color, -1)
    cv2.putText(
        image,
        text,
        (x + pad, y - baseline - pad),
        font,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def draw_preview_header(
    image: np.ndarray,
    image_name: str,
    label_rows: list[tuple[int, np.ndarray]],
) -> None:
    counts: dict[int, int] = {}
    for class_id, _ in label_rows:
        counts[class_id] = counts.get(class_id, 0) + 1
    count_text = ", ".join(
        f"{CLASS_NAMES.get(class_id, class_id)}:{count}" for class_id, count in sorted(counts.items())
    )
    text = f"{image_name} | {count_text or 'no labels'}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (_, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    height = text_height + baseline + 12
    cv2.rectangle(image, (0, 0), (image.shape[1], height), (20, 20, 20), -1)
    cv2.putText(
        image,
        text[:160],
        (8, height - baseline - 5),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


HTML_PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Water Labeler</title>
<style>
:root {
  color-scheme: dark;
  --bg: #15171b;
  --panel: #20242a;
  --panel2: #282d34;
  --text: #edf0f2;
  --muted: #aab2bd;
  --line: #3a414c;
  --cyan: #16d9e8;
  --orange: #ffae00;
}
* { box-sizing: border-box; }
html, body {
  height: 100%;
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 14px/1.4 Arial, sans-serif;
  overscroll-behavior: none;
}
button, select, input { font: inherit; }
.app { display: grid; grid-template-rows: 54px 1fr; min-height: 100%; }
.topbar {
  display: grid;
  grid-template-columns: auto auto 1fr auto;
  gap: 10px;
  align-items: center;
  padding: 8px 12px;
  background: #101216;
  border-bottom: 1px solid var(--line);
}
.group { display: flex; align-items: center; gap: 6px; min-width: 0; }
.frame-controls { min-width: 0; }
#frameRange { min-width: 80px; }
#frameNumber { width: 84px; }
.top-actions { justify-content: flex-end; }
#saveBtn { min-width: 64px; }
.status { color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.main { display: grid; grid-template-columns: minmax(0, 1fr) clamp(340px, 30vw, 420px); min-height: 0; }
.stage {
  position: relative;
  min-width: 0;
  min-height: 0;
  padding: 10px;
  background: #0b0c0f;
  overflow: auto;
  overscroll-behavior: contain;
}
canvas {
  display: block;
  width: auto;
  height: auto;
  margin: auto;
  cursor: crosshair;
  touch-action: none;
  user-select: none;
  -webkit-user-select: none;
  -webkit-touch-callout: none;
}
.side {
  display: grid;
  grid-template-rows: auto auto auto auto minmax(120px, 1fr) auto;
  gap: 12px;
  min-height: 0;
  padding: 12px;
  background: var(--panel);
  border-left: 1px solid var(--line);
}
.panel {
  padding: 12px;
  background: var(--panel2);
  border: 1px solid var(--line);
  border-radius: 6px;
}
.panel-title,
.section-title {
  margin: 0 0 8px;
  color: #c8d0da;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
}
.section-title { margin-top: 10px; }
.section-title:first-child { margin-top: 0; }
.row { display: flex; gap: 8px; align-items: center; margin: 8px 0 0; }
.row > * { min-width: 0; }
button {
  min-height: 36px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: #343a44;
  color: var(--text);
  padding: 0 10px;
  cursor: pointer;
  white-space: nowrap;
}
button:hover { background: #3d4550; }
button:focus-visible, input:focus-visible {
  outline: 2px solid #d4dbe5;
  outline-offset: 2px;
}
button.primary { border-color: #347f8a; background: #12606a; }
button.warn { border-color: #8b6622; background: #614919; }
.zoom-controls button { width: 38px; padding: 0; }
.zoom-reset {
  min-width: 66px;
  width: auto !important;
  padding: 0 10px !important;
}
select, input[type="number"], input[type="text"] {
  height: 34px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: #15191f;
  color: var(--text);
  padding: 0 8px;
}
input[type="range"] { width: 100%; }
.path-input { width: 100%; font-size: 12px; }
.path-note {
  margin-top: 8px;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.35;
  word-break: break-all;
}
.class-toggle { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.class-toggle button { height: 38px; }
.class-toggle .active[data-class="0"] { border-color: var(--cyan); box-shadow: inset 0 0 0 2px var(--cyan); }
.class-toggle .active[data-class="1"] { border-color: var(--orange); box-shadow: inset 0 0 0 2px var(--orange); }
.tool-toggle { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
.tool-toggle .active { border-color: #d4dbe5; box-shadow: inset 0 0 0 2px #d4dbe5; }
.brush-size { display: grid; grid-template-columns: auto 1fr 42px; gap: 8px; align-items: center; }
.compact-row { display: grid; grid-template-columns: auto 1fr; gap: 8px; align-items: center; margin-bottom: 8px; }
.compact-row select { width: 100%; }
.command-panel { display: grid; gap: 12px; }
.command-section {
  padding-top: 12px;
  border-top: 1px solid var(--line);
}
.command-section:first-child { padding-top: 0; border-top: 0; }
.action-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.action-grid.three { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.action-grid button { width: 100%; }
.prop-row { display: grid; grid-template-columns: 68px repeat(3, minmax(0, 1fr)); gap: 8px; }
.prop-row input { width: 100%; }
.list { overflow: auto; min-height: 0; }
.poly {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 8px;
  align-items: center;
  padding: 8px;
  margin-bottom: 6px;
  background: #171b21;
  border: 1px solid var(--line);
  border-radius: 6px;
}
.poly small { color: var(--muted); }
.footer { color: var(--muted); font-size: 12px; }
.floating-mobile-actions {
  display: none;
}
.floating-mobile-actions button {
  box-shadow: 0 10px 24px rgba(0, 0, 0, 0.35);
}
@media (max-width: 900px) {
  .main { grid-template-columns: 1fr; grid-template-rows: minmax(340px, 1fr) auto; }
  .side { border-left: 0; border-top: 1px solid var(--line); grid-template-rows: auto auto auto auto auto auto; }
  .topbar { grid-template-columns: auto 1fr auto; }
  .topbar .status { grid-column: 1 / -1; }
}
@media (max-width: 1100px), (pointer: coarse) {
  .app { grid-template-rows: auto 1fr; }
  .topbar {
    grid-template-columns: auto minmax(0, 1fr);
    grid-auto-rows: auto;
    gap: 8px;
    padding: 8px;
  }
  .nav-controls { grid-column: 1; grid-row: 1; }
  .top-actions { grid-column: 2; grid-row: 1; justify-self: end; }
  .top-actions .zoom-controls,
  #saveBtn {
    display: none;
  }
  .floating-mobile-actions {
    position: fixed;
    left: max(12px, env(safe-area-inset-left));
    right: max(12px, env(safe-area-inset-right));
    bottom: max(12px, env(safe-area-inset-bottom));
    z-index: 50;
    display: grid;
    grid-template-columns: 46px 62px 46px minmax(76px, 1fr);
    gap: 6px;
    max-width: 320px;
  }
  .floating-mobile-actions button {
    width: 100%;
    min-height: 48px;
  }
  .floating-mobile-actions .zoom-reset {
    min-width: 0;
    padding: 0 6px !important;
  }
  .frame-controls {
    grid-column: 1 / -1;
    grid-row: 2;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 72px;
    width: 100%;
  }
  #frameNumber { width: 72px; }
  .topbar .status { grid-column: 1 / -1; grid-row: 3; }
  .stage,
  .side {
    padding-bottom: 82px;
  }
  .tool-toggle,
  .action-grid.three {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .prop-row {
    grid-template-columns: 64px repeat(3, minmax(0, 1fr));
  }
}
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <div class="group nav-controls">
      <button id="prevBtn" title="Previous frame">Prev</button>
      <button id="nextBtn" title="Next frame">Next</button>
    </div>
    <div class="group frame-controls">
      <input id="frameRange" type="range" min="0" max="0" value="0" />
      <input id="frameNumber" type="number" min="0" value="0" />
    </div>
    <div id="status" class="status">Loading</div>
    <div class="group top-actions">
      <div class="group zoom-controls" title="Zoom: + / - or numpad + / -">
        <button id="zoomOutBtn" title="Zoom out (- / numpad -)">-</button>
        <button id="zoomResetBtn" class="zoom-reset" title="Reset zoom">100%</button>
        <button id="zoomInBtn" title="Zoom in (+ / numpad +)">+</button>
      </div>
      <button id="saveBtn" class="primary" title="Save labels">Save</button>
    </div>
  </div>
  <div class="main">
    <div class="stage"><canvas id="canvas"></canvas></div>
    <aside class="side">
      <div class="panel">
        <div class="panel-title">Class</div>
        <div class="class-toggle">
          <button id="class0" data-class="0">water</button>
          <button id="class1" data-class="1" class="active">muddy_water</button>
        </div>
      </div>
      <div class="panel">
        <div class="panel-title">Tool</div>
        <div class="tool-toggle">
          <button id="toolPolygon" class="active">Polygon</button>
          <button id="toolBrush">Brush</button>
          <button id="toolScribble">Scribble</button>
          <button id="toolErase">Erase</button>
        </div>
        <div class="row brush-size">
          <span>Size</span>
          <input id="brushSize" type="range" min="4" max="120" value="36" />
          <span id="brushSizeValue">36</span>
        </div>
        <div class="footer">Save brush edits before Delete or Smooth. Enclosed eraser holes cannot be saved as YOLO polygons; undo or connect the erased area to the outside edge.</div>
      </div>
      <div class="panel">
        <div class="panel-title">Save folder</div>
        <input id="saveDataset" class="path-input" type="text" spellcheck="false" />
        <div class="row">
          <button id="setSaveDatasetBtn" class="primary">Use folder</button>
          <button id="sourceSaveDatasetBtn">Source folder</button>
        </div>
        <div id="saveTargetStatus" class="path-note"></div>
      </div>
      <div class="panel command-panel">
        <div class="command-section">
          <div class="section-title">Polygon</div>
          <div class="action-grid three">
            <button id="finishBtn" class="primary">Finish</button>
            <button id="undoPointBtn">Undo point</button>
            <button id="cancelBtn">Cancel</button>
          </div>
        </div>
        <div class="command-section">
          <div class="section-title">Frame</div>
          <div class="action-grid three">
            <button id="copyPrevBtn">Copy previous</button>
            <button id="emptySaveBtn">Save empty</button>
            <button id="clearBtn" class="warn">Clear</button>
          </div>
        </div>
        <div class="command-section">
          <div class="section-title">Cleanup</div>
          <div class="row compact-row">
            <span>Scribble</span>
            <select id="scribbleMode">
              <option value="strict" selected>Strict</option>
              <option value="normal">Normal</option>
              <option value="wide">Wide</option>
            </select>
          </div>
          <div class="action-grid three">
            <button id="fillOutlineBtn">Fill outline</button>
            <button id="expandScribbleBtn" class="primary">Expand scribble</button>
            <button id="clearScribbleBtn">Clear scribble</button>
            <button id="refineBtn" class="primary">Auto refine</button>
            <button id="smoothBtn">Smooth all</button>
          </div>
        </div>
        <div class="command-section">
          <div class="section-title">Propagate</div>
          <div class="prop-row">
            <input id="propRadius" type="number" min="1" max="120" value="6" title="Frames to propagate" />
            <button id="propPrevBtn">Prev</button>
            <button id="propNextBtn">Next</button>
            <button id="propBothBtn">Both</button>
          </div>
        </div>
      </div>
      <div id="polyList" class="list"></div>
      <div id="stats" class="footer"></div>
    </aside>
  </div>
  <div class="floating-mobile-actions" aria-label="Mobile quick actions">
    <button id="mobileZoomOutBtn" title="Zoom out">-</button>
    <button id="mobileZoomResetBtn" class="zoom-reset" title="Reset zoom">100%</button>
    <button id="mobileZoomInBtn" title="Zoom in">+</button>
    <button id="mobileSaveBtn" class="primary" title="Save labels">Save</button>
  </div>
</div>
<script>
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const stageEl = document.querySelector(".stage");
const statusEl = document.getElementById("status");
const statsEl = document.getElementById("stats");
const rangeEl = document.getElementById("frameRange");
const frameNumberEl = document.getElementById("frameNumber");
const polyListEl = document.getElementById("polyList");
const brushSizeEl = document.getElementById("brushSize");
const brushSizeValueEl = document.getElementById("brushSizeValue");
const scribbleModeEl = document.getElementById("scribbleMode");
const saveDatasetEl = document.getElementById("saveDataset");
const saveTargetStatusEl = document.getElementById("saveTargetStatus");
const zoomResetBtn = document.getElementById("zoomResetBtn");
const colors = {0: "#16d9e8", 1: "#ffae00"};
const maskColors = {0: "rgb(255,0,0)", 1: "rgb(0,255,0)"};
const overlayColors = {0: "rgba(22,217,232,0.34)", 1: "rgba(255,174,0,0.34)"};
const names = {0: "water", 1: "muddy_water"};
const zoomLevels = [0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3, 4, 6];

["touchstart", "touchmove", "touchend", "touchcancel"].forEach(type => {
  canvas.addEventListener(type, evt => evt.preventDefault(), {passive: false});
});

let index = Number(new URLSearchParams(location.search).get("index") || 0);
let count = 0;
let labels = [];
let current = [];
let currentClass = 1;
let image = new Image();
let imageName = "";
let dirty = false;
let toolMode = "polygon";
let painting = false;
let lastPaint = null;
let brushDirty = false;
let sourceDataset = "";
let saveDataset = "";
let undoStack = [];
let zoom = 1;
const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d", {willReadFrequently: true});
const overlayCanvas = document.createElement("canvas");
const overlayCtx = overlayCanvas.getContext("2d");
const scribbleMaskCanvas = document.createElement("canvas");
const scribbleMaskCtx = scribbleMaskCanvas.getContext("2d", {willReadFrequently: true});
const scribbleOverlayCanvas = document.createElement("canvas");
const scribbleOverlayCtx = scribbleOverlayCanvas.getContext("2d");
let scribbleDirty = false;

function setClass(id) {
  currentClass = id;
  document.querySelectorAll(".class-toggle button").forEach(btn => {
    btn.classList.toggle("active", Number(btn.dataset.class) === id);
  });
}

function setTool(mode) {
  if (mode !== "polygon" && maskCanvas.width !== canvas.width) setupBrushMaskFromLabels();
  if (mode === "scribble" && scribbleMaskCanvas.width !== canvas.width) setupScribbleLayer();
  toolMode = mode;
  canvas.style.cursor = mode === "polygon" ? "crosshair" : "none";
  document.getElementById("toolPolygon").classList.toggle("active", mode === "polygon");
  document.getElementById("toolBrush").classList.toggle("active", mode === "brush");
  document.getElementById("toolScribble").classList.toggle("active", mode === "scribble");
  document.getElementById("toolErase").classList.toggle("active", mode === "erase");
  draw();
}

function fitCanvasScale() {
  if (!canvas.width || !canvas.height || !stageEl) return 1;
  const availableWidth = Math.max(1, stageEl.clientWidth - 20);
  const availableHeight = Math.max(1, stageEl.clientHeight - 20);
  return Math.min(1, availableWidth / canvas.width, availableHeight / canvas.height);
}

function updateZoomLabel() {
  if (zoomResetBtn) zoomResetBtn.textContent = `${Math.round(zoom * 100)}%`;
}

function applyZoom(preserveCenter = true) {
  if (!canvas.width || !canvas.height) {
    updateZoomLabel();
    return;
  }
  const oldRect = canvas.getBoundingClientRect();
  const centerX = stageEl.scrollLeft + stageEl.clientWidth / 2 - canvas.offsetLeft;
  const centerY = stageEl.scrollTop + stageEl.clientHeight / 2 - canvas.offsetTop;
  const relX = oldRect.width > 0 ? centerX / oldRect.width : 0.5;
  const relY = oldRect.height > 0 ? centerY / oldRect.height : 0.5;
  const displayScale = fitCanvasScale() * zoom;
  canvas.style.width = `${Math.max(1, Math.round(canvas.width * displayScale))}px`;
  canvas.style.height = `${Math.max(1, Math.round(canvas.height * displayScale))}px`;
  updateZoomLabel();
  if (!preserveCenter) return;
  requestAnimationFrame(() => {
    const newRect = canvas.getBoundingClientRect();
    stageEl.scrollLeft = canvas.offsetLeft + relX * newRect.width - stageEl.clientWidth / 2;
    stageEl.scrollTop = canvas.offsetTop + relY * newRect.height - stageEl.clientHeight / 2;
  });
}

function setZoom(nextZoom, preserveCenter = true) {
  zoom = Math.max(zoomLevels[0], Math.min(zoomLevels[zoomLevels.length - 1], nextZoom));
  applyZoom(preserveCenter);
}

function stepZoom(direction) {
  if (direction > 0) {
    setZoom(zoomLevels.find(level => level > zoom + 0.001) || zoomLevels[zoomLevels.length - 1]);
  } else {
    const lower = [...zoomLevels].reverse().find(level => level < zoom - 0.001) || zoomLevels[0];
    setZoom(lower);
  }
}

function setSaveTargetInfo(target) {
  if (!target) return;
  sourceDataset = target.source_dataset || sourceDataset;
  saveDataset = target.save_dataset || saveDataset;
  if (saveDatasetEl && document.activeElement !== saveDatasetEl) saveDatasetEl.value = saveDataset || "";
  if (saveTargetStatusEl) saveTargetStatusEl.textContent = saveDataset ? `Saving to ${saveDataset}` : "";
}

function snapshotState() {
  return {
    labels: JSON.parse(JSON.stringify(labels)),
    current: JSON.parse(JSON.stringify(current)),
    brushDirty,
    scribbleDirty,
    mask: maskCanvas.width ? maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height) : null,
    overlay: overlayCanvas.width ? overlayCtx.getImageData(0, 0, overlayCanvas.width, overlayCanvas.height) : null,
    scribbleMask: scribbleMaskCanvas.width ? scribbleMaskCtx.getImageData(0, 0, scribbleMaskCanvas.width, scribbleMaskCanvas.height) : null,
    scribbleOverlay: scribbleOverlayCanvas.width ? scribbleOverlayCtx.getImageData(0, 0, scribbleOverlayCanvas.width, scribbleOverlayCanvas.height) : null,
  };
}

function pushUndoState() {
  undoStack.push(snapshotState());
  if (undoStack.length > 24) undoStack.shift();
}

function restoreState(state) {
  labels = state.labels || [];
  current = state.current || [];
  brushDirty = Boolean(state.brushDirty);
  scribbleDirty = Boolean(state.scribbleDirty);
  if (state.mask && state.overlay) {
    maskCanvas.width = state.mask.width;
    maskCanvas.height = state.mask.height;
    overlayCanvas.width = state.overlay.width;
    overlayCanvas.height = state.overlay.height;
    maskCtx.putImageData(state.mask, 0, 0);
    overlayCtx.putImageData(state.overlay, 0, 0);
  } else {
    setupBrushMaskFromLabels();
  }
  if (state.scribbleMask && state.scribbleOverlay) {
    scribbleMaskCanvas.width = state.scribbleMask.width;
    scribbleMaskCanvas.height = state.scribbleMask.height;
    scribbleOverlayCanvas.width = state.scribbleOverlay.width;
    scribbleOverlayCanvas.height = state.scribbleOverlay.height;
    scribbleMaskCtx.putImageData(state.scribbleMask, 0, 0);
    scribbleOverlayCtx.putImageData(state.scribbleOverlay, 0, 0);
  } else {
    setupScribbleLayer();
  }
  dirty = true;
  updateList();
  draw();
}

function undoLast() {
  const state = undoStack.pop();
  if (state) {
    restoreState(state);
    return;
  }
  if (current.length) {
    current.pop();
    dirty = true;
    draw();
  }
}

async function loadFrame(nextIndex) {
  if (dirty && !confirm("Unsaved labels will be lost. Continue?")) return;
  index = Math.max(0, Math.min(count ? count - 1 : nextIndex, nextIndex));
  const res = await fetch(`/api/labels?index=${index}`);
  const data = await res.json();
  index = data.index;
  count = data.count;
  labels = data.labels || [];
  current = [];
  undoStack = [];
  imageName = data.name;
  setSaveTargetInfo(data.save_target);
  dirty = false;
  brushDirty = false;
  scribbleDirty = false;
  painting = false;
  lastPaint = null;
  rangeEl.max = Math.max(0, count - 1);
  rangeEl.value = index;
  frameNumberEl.max = Math.max(0, count - 1);
  frameNumberEl.value = index;
  image = new Image();
  image.onload = () => {
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    applyZoom(false);
    setupBrushMaskFromLabels();
    setupScribbleLayer();
    draw();
  };
  image.src = `/image?index=${index}&t=${Date.now()}`;
  updateList();
  await loadStats();
}

async function loadStats() {
  const res = await fetch("/api/stats");
  const data = await res.json();
  statsEl.textContent = `labeled ${data.labeled_images}/${data.images} | water ${data.polygons_by_class["0"]} | muddy ${data.polygons_by_class["1"]}`;
  statusEl.textContent = `${index + 1}/${count} | ${imageName}`;
  setSaveTargetInfo(data);
}

async function setSaveDataset(path) {
  if (dirty && !confirm("Unsaved labels will be saved before changing folder. Continue?")) return;
  if (dirty && !(await saveLabels(false))) return;
  const target = String(path || "").trim();
  if (!target) return;
  const res = await fetch(`/api/save-target?index=${index}`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({dataset: target}),
  });
  if (!res.ok) {
    statusEl.textContent = `Save folder failed: ${await responseErrorText(res)}`;
    return;
  }
  const data = await res.json();
  labels = data.labels || [];
  setSaveTargetInfo(data.save_target);
  brushDirty = false;
  scribbleDirty = false;
  setupBrushMaskFromLabels();
  setupScribbleLayer();
  updateList();
  draw();
  await loadStats();
}

async function responseErrorText(res) {
  const text = await res.text();
  try {
    const data = JSON.parse(text);
    return data.error || text;
  } catch {
    return text.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim() || res.statusText;
  }
}

function canvasPoint(evt) {
  const rect = canvas.getBoundingClientRect();
  return [
    Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width)),
    Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height)),
  ];
}

function canvasPixel(evt) {
  const point = canvasPoint(evt);
  return [
    Math.max(0, Math.min(canvas.width - 1, point[0] * canvas.width)),
    Math.max(0, Math.min(canvas.height - 1, point[1] * canvas.height)),
  ];
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (image.complete) ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  if (brushDirty || toolMode !== "polygon") {
    ctx.drawImage(overlayCanvas, 0, 0);
  } else {
    labels.forEach((label, idx) => drawPolygon(label.points, label.class_id, idx === -1, true));
  }
  if (scribbleDirty) ctx.drawImage(scribbleOverlayCanvas, 0, 0);
  if (current.length) drawPolygon(current, currentClass, true, false);
  if (lastPaint && toolMode !== "polygon") drawBrushCursor(lastPaint);
}

function drawPolygon(points, classId, active, closed) {
  if (!points.length) return;
  const color = colors[classId] || "#ffffff";
  ctx.save();
  ctx.beginPath();
  points.forEach((point, idx) => {
    const x = point[0] * canvas.width;
    const y = point[1] * canvas.height;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  if (closed && points.length >= 3) ctx.closePath();
  if (closed && points.length >= 3) {
    ctx.globalAlpha = 0.28;
    ctx.fillStyle = color;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = active ? 5 : 3;
  ctx.stroke();
  points.forEach(point => {
    ctx.beginPath();
    ctx.arc(point[0] * canvas.width, point[1] * canvas.height, 5, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#0b0c0f";
    ctx.stroke();
  });
  ctx.restore();
}

function finishPolygon() {
  if (current.length < 3) return;
  pushUndoState();
  const label = {class_id: currentClass, points: current.slice()};
  appendLabels([label]);
  current = [];
  dirty = true;
  updateList();
  draw();
}

function appendLabels(newLabels) {
  labels.push(...newLabels);
  if (brushDirty) {
    // Keep the authoritative brush pixels, including unsaved erasures, while
    // adding the new polygon to both canvases used for display and saving.
    newLabels.forEach(label => {
      fillPolygonOnContext(maskCtx, label.points, maskColors[label.class_id] || maskColors[1]);
      fillPolygonOnContext(overlayCtx, label.points, overlayColors[label.class_id] || overlayColors[1]);
    });
  } else {
    setupBrushMaskFromLabels();
  }
}

function setupBrushMaskFromLabels() {
  if (!canvas.width || !canvas.height) return;
  maskCanvas.width = canvas.width;
  maskCanvas.height = canvas.height;
  overlayCanvas.width = canvas.width;
  overlayCanvas.height = canvas.height;
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  labels.forEach(label => {
    fillPolygonOnContext(maskCtx, label.points, maskColors[label.class_id] || maskColors[1]);
    fillPolygonOnContext(overlayCtx, label.points, overlayColors[label.class_id] || overlayColors[1]);
  });
}

function setupScribbleLayer() {
  if (!canvas.width || !canvas.height) return;
  scribbleMaskCanvas.width = canvas.width;
  scribbleMaskCanvas.height = canvas.height;
  scribbleOverlayCanvas.width = canvas.width;
  scribbleOverlayCanvas.height = canvas.height;
  scribbleMaskCtx.clearRect(0, 0, scribbleMaskCanvas.width, scribbleMaskCanvas.height);
  scribbleOverlayCtx.clearRect(0, 0, scribbleOverlayCanvas.width, scribbleOverlayCanvas.height);
  scribbleDirty = false;
}

function fillPolygonOnContext(targetCtx, points, fillStyle) {
  if (!points || points.length < 3) return;
  targetCtx.save();
  targetCtx.beginPath();
  points.forEach((point, idx) => {
    const x = point[0] * canvas.width;
    const y = point[1] * canvas.height;
    if (idx === 0) targetCtx.moveTo(x, y);
    else targetCtx.lineTo(x, y);
  });
  targetCtx.closePath();
  targetCtx.fillStyle = fillStyle;
  targetCtx.fill();
  targetCtx.restore();
}

function paintAt(evt) {
  if (toolMode === "polygon") return;
  const point = canvasPixel(evt);
  if (!lastPaint) lastPaint = point;
  paintLine(lastPaint, point);
  lastPaint = point;
  dirty = true;
  if (toolMode === "scribble") scribbleDirty = true;
  else brushDirty = true;
  draw();
}

function paintLine(from, to) {
  const size = Number(brushSizeEl.value || 36);
  if (toolMode === "scribble") {
    drawBrushLine(scribbleMaskCtx, from, to, size, maskColors[currentClass] || maskColors[1]);
    drawBrushLine(scribbleOverlayCtx, from, to, size, scribbleOverlayColor(currentClass));
    scribbleDirty = true;
    return;
  }
  drawBrushLine(maskCtx, from, to, size, toolMode === "erase" ? null : (maskColors[currentClass] || maskColors[1]));
  drawBrushLine(overlayCtx, from, to, size, toolMode === "erase" ? null : (overlayColors[currentClass] || overlayColors[1]));
}

function scribbleOverlayColor(classId) {
  return classId === 0 ? "rgba(22,217,232,0.72)" : "rgba(255,174,0,0.72)";
}

function drawBrushLine(targetCtx, from, to, size, color) {
  targetCtx.save();
  targetCtx.lineCap = "round";
  targetCtx.lineJoin = "round";
  targetCtx.lineWidth = size;
  if (color === null) {
    targetCtx.globalCompositeOperation = "destination-out";
    targetCtx.strokeStyle = "rgba(0,0,0,1)";
  } else {
    targetCtx.globalCompositeOperation = "source-over";
    targetCtx.strokeStyle = color;
  }
  targetCtx.beginPath();
  targetCtx.moveTo(from[0], from[1]);
  targetCtx.lineTo(to[0], to[1]);
  targetCtx.stroke();
  targetCtx.restore();
}

function drawBrushCursor(point) {
  ctx.save();
  ctx.beginPath();
  ctx.arc(point[0], point[1], Number(brushSizeEl.value || 36) / 2, 0, Math.PI * 2);
  ctx.strokeStyle = toolMode === "erase" ? "#ffffff" : (colors[currentClass] || "#ffffff");
  ctx.lineWidth = 2;
  ctx.setLineDash([8, 6]);
  ctx.stroke();
  ctx.restore();
}

function clearScribble() {
  pushUndoState();
  setupScribbleLayer();
  dirty = true;
  draw();
}

function fillCurrentOutline() {
  if (!maskCanvas.width || !maskCanvas.height) return;
  pushUndoState();
  const width = maskCanvas.width;
  const height = maskCanvas.height;
  const n = width * height;
  const maskImage = maskCtx.getImageData(0, 0, width, height);
  const overlayImage = overlayCtx.getImageData(0, 0, width, height);
  const maskData = maskImage.data;
  const overlayData = overlayImage.data;
  const selected = new Uint8Array(n);
  const outside = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const offset = i * 4;
    const alpha = maskData[offset + 3];
    if (alpha <= 12) continue;
    const red = maskData[offset];
    const green = maskData[offset + 1];
    selected[i] = currentClass === 0 ? Number(red >= green) : Number(green > red);
  }

  const queue = new Int32Array(n);
  let head = 0;
  let tail = 0;
  function pushIfOutside(idx) {
    if (idx < 0 || idx >= n || selected[idx] || outside[idx]) return;
    outside[idx] = 1;
    queue[tail++] = idx;
  }
  for (let x = 0; x < width; x++) {
    pushIfOutside(x);
    pushIfOutside((height - 1) * width + x);
  }
  for (let y = 0; y < height; y++) {
    pushIfOutside(y * width);
    pushIfOutside(y * width + width - 1);
  }
  while (head < tail) {
    const idx = queue[head++];
    const x = idx % width;
    if (x > 0) pushIfOutside(idx - 1);
    if (x < width - 1) pushIfOutside(idx + 1);
    if (idx >= width) pushIfOutside(idx - width);
    if (idx < n - width) pushIfOutside(idx + width);
  }

  const maskColor = currentClass === 0 ? [255, 0, 0, 255] : [0, 255, 0, 255];
  const overlayColor = currentClass === 0 ? [22, 217, 232, 87] : [255, 174, 0, 87];
  let changed = 0;
  for (let i = 0; i < n; i++) {
    if (selected[i] || outside[i]) continue;
    const offset = i * 4;
    maskData[offset] = maskColor[0];
    maskData[offset + 1] = maskColor[1];
    maskData[offset + 2] = maskColor[2];
    maskData[offset + 3] = maskColor[3];
    overlayData[offset] = overlayColor[0];
    overlayData[offset + 1] = overlayColor[1];
    overlayData[offset + 2] = overlayColor[2];
    overlayData[offset + 3] = overlayColor[3];
    changed++;
  }
  if (!changed) {
    undoStack.pop();
    statusEl.textContent = "No closed brush outline to fill";
    return;
  }
  maskCtx.putImageData(maskImage, 0, 0);
  overlayCtx.putImageData(overlayImage, 0, 0);
  brushDirty = true;
  dirty = true;
  draw();
}

function requireSavedBrushEdits(action) {
  if (!brushDirty) return true;
  statusEl.textContent = `Save brush edits before ${action}. Polygon rows will then match the edited mask.`;
  return false;
}

function deletePolygon(idx) {
  if (!requireSavedBrushEdits("deleting polygons")) return;
  pushUndoState();
  labels.splice(idx, 1);
  setupBrushMaskFromLabels();
  dirty = true;
  updateList();
  draw();
}

function updateList() {
  polyListEl.innerHTML = "";
  labels.forEach((label, idx) => {
    const item = document.createElement("div");
    item.className = "poly";
    const text = document.createElement("div");
    text.innerHTML = `<strong style="color:${colors[label.class_id] || "#fff"}">${names[label.class_id] || label.class_id}</strong><br><small>${label.points.length} points</small>`;
    const del = document.createElement("button");
    del.textContent = "Delete";
    del.onclick = () => deletePolygon(idx);
    item.appendChild(text);
    item.appendChild(del);
    polyListEl.appendChild(item);
  });
}

async function saveLabels(empty=false) {
  if (!empty) finishPolygon();
  if (!empty && scribbleDirty) {
    statusEl.textContent = "Expand or clear scribble before saving";
    return false;
  }
  const body = JSON.stringify({
    labels: empty ? [] : labels,
    mask_png: (!empty && brushDirty) ? maskCanvas.toDataURL("image/png") : null,
  });
  const res = await fetch(`/api/labels?index=${index}`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body,
  });
  if (!res.ok) {
    statusEl.textContent = `Save failed: ${await responseErrorText(res)}`;
    return false;
  }
  const data = await res.json();
  labels = data.labels || [];
  current = [];
  dirty = false;
  brushDirty = false;
  scribbleDirty = false;
  undoStack = [];
  setupBrushMaskFromLabels();
  setupScribbleLayer();
  updateList();
  draw();
  await loadStats();
  return true;
}

async function expandScribble() {
  if (!scribbleDirty) {
    statusEl.textContent = "Draw scribble strokes first";
    return;
  }
  pushUndoState();
  const res = await fetch(`/api/scribble?index=${index}`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      class_id: currentClass,
      mode: scribbleModeEl ? scribbleModeEl.value : "strict",
      mask_png: scribbleMaskCanvas.toDataURL("image/png"),
    }),
  });
  if (!res.ok) {
    undoStack.pop();
    statusEl.textContent = `Scribble failed: ${await responseErrorText(res)}`;
    return;
  }
  const data = await res.json();
  appendLabels(data.labels || []);
  setupScribbleLayer();
  dirty = true;
  updateList();
  draw();
  statusEl.textContent = `Scribble expanded (${data.mode || "strict"}): ${data.labels?.length || 0} polygons | area ${data.area || 0}`;
}

async function copyPrevious() {
  if (index <= 0) return;
  pushUndoState();
  const res = await fetch(`/api/labels?index=${index - 1}`);
  const data = await res.json();
  labels = JSON.parse(JSON.stringify(data.labels || []));
  current = [];
  brushDirty = false;
  scribbleDirty = false;
  setupBrushMaskFromLabels();
  setupScribbleLayer();
  dirty = true;
  updateList();
  draw();
}

async function refineCurrent(mode="color") {
  if (current.length < 3) {
    statusEl.textContent = "Draw a rough polygon first";
    return;
  }
  pushUndoState();
  const res = await fetch(`/api/refine?index=${index}`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({label: {class_id: currentClass, points: current}, mode}),
  });
  if (!res.ok) {
    undoStack.pop();
    statusEl.textContent = `Refine failed: ${await responseErrorText(res)}`;
    return;
  }
  const data = await res.json();
  appendLabels(data.labels || []);
  current = [];
  dirty = true;
  updateList();
  draw();
}

async function smoothAll() {
  if (!requireSavedBrushEdits("smoothing polygons")) return;
  if (!labels.length) return;
  pushUndoState();
  const nextLabels = [];
  for (const label of labels) {
    const res = await fetch(`/api/refine?index=${index}`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({label, mode: "smooth"}),
    });
    if (!res.ok) {
      undoStack.pop();
      statusEl.textContent = `Smooth failed: ${await responseErrorText(res)}`;
      return;
    }
    const data = await res.json();
    nextLabels.push(...(data.labels || []));
  }
  labels = nextLabels;
  setupBrushMaskFromLabels();
  dirty = true;
  updateList();
  draw();
}

async function propagate(direction) {
  if (dirty && !(await saveLabels(false))) return;
  const radius = Math.max(1, Math.min(120, Number(document.getElementById("propRadius").value || 6)));
  const res = await fetch(`/api/propagate?index=${index}`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({labels, radius, direction, overwrite: true}),
  });
  const data = await res.json();
  statsEl.textContent = `copied ${data.changed} frames | labeled ${data.labeled_images}/${data.images}`;
  await loadStats();
}

canvas.addEventListener("pointerdown", evt => {
  if (toolMode === "polygon") return;
  evt.preventDefault();
  pushUndoState();
  painting = true;
  canvas.setPointerCapture(evt.pointerId);
  lastPaint = canvasPixel(evt);
  paintAt(evt);
});
canvas.addEventListener("pointermove", evt => {
  if (toolMode === "polygon") return;
  evt.preventDefault();
  if (painting) paintAt(evt);
  else {
    lastPaint = canvasPixel(evt);
    draw();
  }
});
canvas.addEventListener("pointerup", evt => {
  if (toolMode === "polygon") return;
  evt.preventDefault();
  painting = false;
  lastPaint = canvasPixel(evt);
  draw();
});
canvas.addEventListener("pointerleave", () => {
  painting = false;
  lastPaint = null;
  draw();
});
canvas.addEventListener("click", evt => {
  if (toolMode !== "polygon") return;
  pushUndoState();
  current.push(canvasPoint(evt));
  dirty = true;
  draw();
});
canvas.addEventListener("dblclick", evt => {
  if (toolMode !== "polygon") return;
  evt.preventDefault();
  finishPolygon();
});
document.getElementById("class0").onclick = () => setClass(0);
document.getElementById("class1").onclick = () => setClass(1);
document.getElementById("toolPolygon").onclick = () => setTool("polygon");
document.getElementById("toolBrush").onclick = () => setTool("brush");
document.getElementById("toolScribble").onclick = () => setTool("scribble");
document.getElementById("toolErase").onclick = () => setTool("erase");
document.getElementById("finishBtn").onclick = finishPolygon;
document.getElementById("undoPointBtn").onclick = undoLast;
document.getElementById("cancelBtn").onclick = () => { pushUndoState(); current = []; dirty = true; draw(); };
document.getElementById("clearBtn").onclick = () => {
  pushUndoState();
  labels = [];
  current = [];
  dirty = true;
  brushDirty = false;
  scribbleDirty = false;
  setupBrushMaskFromLabels();
  setupScribbleLayer();
  updateList();
  draw();
};
document.getElementById("copyPrevBtn").onclick = copyPrevious;
document.getElementById("emptySaveBtn").onclick = () => saveLabels(true);
document.getElementById("fillOutlineBtn").onclick = fillCurrentOutline;
document.getElementById("expandScribbleBtn").onclick = expandScribble;
document.getElementById("clearScribbleBtn").onclick = clearScribble;
document.getElementById("refineBtn").onclick = () => refineCurrent("color");
document.getElementById("smoothBtn").onclick = smoothAll;
document.getElementById("propPrevBtn").onclick = () => propagate("prev");
document.getElementById("propNextBtn").onclick = () => propagate("next");
document.getElementById("propBothBtn").onclick = () => propagate("both");
document.getElementById("saveBtn").onclick = () => saveLabels(false);
document.getElementById("prevBtn").onclick = () => loadFrame(index - 1);
document.getElementById("nextBtn").onclick = () => loadFrame(index + 1);
document.getElementById("setSaveDatasetBtn").onclick = () => setSaveDataset(saveDatasetEl.value);
document.getElementById("sourceSaveDatasetBtn").onclick = () => setSaveDataset(sourceDataset);
document.getElementById("zoomOutBtn").onclick = () => stepZoom(-1);
document.getElementById("zoomInBtn").onclick = () => stepZoom(1);
document.getElementById("zoomResetBtn").onclick = () => setZoom(1);
document.getElementById("mobileZoomOutBtn").onclick = () => stepZoom(-1);
document.getElementById("mobileZoomInBtn").onclick = () => stepZoom(1);
document.getElementById("mobileZoomResetBtn").onclick = () => setZoom(1);
document.getElementById("mobileSaveBtn").onclick = () => saveLabels(false);
brushSizeEl.addEventListener("input", () => {
  brushSizeValueEl.textContent = brushSizeEl.value;
  draw();
});
rangeEl.addEventListener("change", () => loadFrame(Number(rangeEl.value)));
frameNumberEl.addEventListener("change", () => loadFrame(Number(frameNumberEl.value)));
window.addEventListener("resize", () => applyZoom(false));
window.addEventListener("keydown", evt => {
  const key = evt.key.toLowerCase();
  const targetTag = evt.target?.tagName || "";
  if (["INPUT", "TEXTAREA", "SELECT"].includes(targetTag)) return;
  const isZoomInKey = evt.code === "NumpadAdd" || evt.key === "+" || evt.key === "=";
  const isZoomOutKey = evt.code === "NumpadSubtract" || evt.key === "-" || evt.key === "_";
  if (isZoomInKey || isZoomOutKey) {
    evt.preventDefault();
    stepZoom(isZoomInKey ? 1 : -1);
    return;
  }
  if ((evt.ctrlKey || evt.metaKey) && key === "z") {
    evt.preventDefault();
    undoLast();
    return;
  }
  if (evt.key === "1") setClass(0);
  if (evt.key === "2") setClass(1);
  if (key === "p") setTool("polygon");
  if (key === "b") setTool("brush");
  if (key === "g") setTool("scribble");
  if (key === "e") setTool("erase");
  if (evt.key === "Enter") finishPolygon();
  if (key === "s") saveLabels(false);
  if (key === "a") loadFrame(index - 1);
  if (key === "d") loadFrame(index + 1);
  if (key === "z") undoLast();
  if (evt.key === "Escape") { current = []; draw(); }
});
setClass(1);
loadFrame(index);
</script>
</body>
</html>
"""


def main() -> int:
    args = build_parser().parse_args()
    log_path = Path(args.log_file) if args.log_file else None
    try:
        store = LabelStore(Path(args.dataset), Path(args.save_dataset) if args.save_dataset else None)
        server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    except Exception as exc:  # noqa: BLE001
        write_log(log_path, f"startup failed: {exc}\n{traceback.format_exc()}")
        raise

    url = f"http://{args.host}:{args.port}"
    message = (
        f"labeler running: {url}\n"
        f"source dataset: {store.source_dataset_dir.resolve()}\n"
        f"save dataset: {store.save_dataset_dir.resolve()}\n"
        "press Ctrl+C to stop"
    )
    print(message)
    write_log(log_path, message)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        write_log(log_path, "stopped by KeyboardInterrupt")
    except Exception as exc:  # noqa: BLE001
        write_log(log_path, f"server failed: {exc}\n{traceback.format_exc()}")
        raise
    finally:
        server.server_close()
    return 0


def write_log(log_path: Path | None, message: str) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as file:
        file.write(message.rstrip() + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
