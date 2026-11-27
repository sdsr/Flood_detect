from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.water_edge_segmenter import postprocess_mask


def cleanup_flood_mask(
    mask: np.ndarray,
    *,
    min_area: int = 4800,
    close_kernel: int = 11,
    fill_holes: bool = True,
    edge_snap_pixels: int = 32,
    edge_snap_left_pixels: int = 64,
) -> np.ndarray:
    return postprocess_mask(
        mask,
        min_area=max(1, int(min_area)),
        kernel_size=1,
        border_margin=0,
        open_kernel_size=0,
        close_kernel_size=max(0, int(close_kernel)),
        erode_kernel_size=0,
        dilate_kernel_size=0,
        fill_holes=fill_holes,
        edge_snap_pixels=max(0, int(edge_snap_pixels)),
        edge_snap_left_pixels=max(0, int(edge_snap_left_pixels)),
    )


def polygon_mask(shape: tuple[int, int], polygons) -> np.ndarray:
    height, width = shape
    mask = np.zeros(shape, dtype=np.uint8)
    if not polygons:
        mask.fill(255)
        return mask
    for polygon in polygons:
        points = np.asarray(
            [
                (
                    int(np.clip(x, 0.0, 1.0) * width),
                    int(np.clip(y, 0.0, 1.0) * height),
                )
                for x, y in polygon
            ],
            dtype=np.int32,
        )
        if len(points) >= 3:
            cv2.fillPoly(mask, [points], 255)
    return mask


def connected_masks(mask: np.ndarray, min_area: int) -> list[np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    components: list[np.ndarray] = []
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) < min_area:
            continue
        components.append(np.where(labels == index, 255, 0).astype(np.uint8))
    return components


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    first_on = first > 0
    second_on = second > 0
    union = int(np.logical_or(first_on, second_on).sum())
    if union == 0:
        return 0.0
    return float(np.logical_and(first_on, second_on).sum()) / union


@dataclass
class _RegionTrack:
    track_id: int
    score_mask: np.ndarray
    binary_mask: np.ndarray
    hits: deque[bool] = field(default_factory=lambda: deque(maxlen=5))
    misses: int = 0
    active: bool = False


class RegionHysteresisFilter:
    """Track connected regions and smooth each region instead of voting per pixel."""

    def __init__(
        self,
        *,
        min_area: int = 4800,
        on_conf: float = 0.28,
        off_conf: float = 0.16,
        confirm_hits: int = 3,
        hold_frames: int = 18,
        ema_alpha: float = 0.28,
        ema_threshold: float = 0.34,
        match_iou: float = 0.08,
    ) -> None:
        self.min_area = max(1, int(min_area))
        self.on_conf = float(on_conf)
        self.off_conf = float(off_conf)
        self.confirm_hits = max(1, int(confirm_hits))
        self.hold_frames = max(0, int(hold_frames))
        self.ema_alpha = float(np.clip(ema_alpha, 0.01, 1.0))
        self.ema_threshold = float(np.clip(ema_threshold, 0.01, 0.99))
        self.match_iou = float(np.clip(match_iou, 0.0, 1.0))
        self.tracks: list[_RegionTrack] = []
        self.next_track_id = 1

    def update(self, low_mask: np.ndarray, confidence_map: np.ndarray) -> np.ndarray:
        components = connected_masks(low_mask, self.min_area)
        component_scores = [
            float(confidence_map[component > 0].max()) if np.any(component > 0) else 0.0
            for component in components
        ]

        pairs: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(self.tracks):
            for component_index, component in enumerate(components):
                overlap = mask_iou(track.binary_mask, component)
                if overlap >= self.match_iou:
                    pairs.append((overlap, track_index, component_index))
        pairs.sort(reverse=True)

        matched_tracks: set[int] = set()
        matched_components: set[int] = set()
        for _overlap, track_index, component_index in pairs:
            if track_index in matched_tracks or component_index in matched_components:
                continue
            matched_tracks.add(track_index)
            matched_components.add(component_index)
            track = self.tracks[track_index]
            current = (components[component_index] > 0).astype(np.float32)
            if track.score_mask.shape != current.shape:
                track.score_mask = current
            else:
                track.score_mask = (
                    track.score_mask * (1.0 - self.ema_alpha)
                    + current * self.ema_alpha
                )
            track.binary_mask = np.where(
                track.score_mask >= self.ema_threshold, 255, 0
            ).astype(np.uint8)
            track.hits.append(component_scores[component_index] >= self.on_conf)
            track.misses = 0
            if sum(track.hits) >= self.confirm_hits:
                track.active = True

        survivors: list[_RegionTrack] = []
        for track_index, track in enumerate(self.tracks):
            if track_index not in matched_tracks:
                track.misses += 1
                track.hits.append(False)
                track.score_mask *= 0.985
                track.binary_mask = np.where(
                    track.score_mask >= self.ema_threshold, 255, 0
                ).astype(np.uint8)
            if track.misses <= self.hold_frames:
                survivors.append(track)
        self.tracks = survivors

        for component_index, component in enumerate(components):
            if component_index in matched_components:
                continue
            score = component_scores[component_index]
            if score < self.off_conf:
                continue
            hit_history: deque[bool] = deque(maxlen=5)
            hit_history.append(score >= self.on_conf)
            current = (component > 0).astype(np.float32)
            self.tracks.append(
                _RegionTrack(
                    track_id=self.next_track_id,
                    score_mask=current,
                    binary_mask=component.copy(),
                    hits=hit_history,
                    active=False,
                )
            )
            self.next_track_id += 1

        output = np.zeros_like(low_mask)
        for track in self.tracks:
            if track.active:
                output[track.binary_mask > 0] = 255
        return cleanup_flood_mask(output, min_area=self.min_area)


class CalmTemporalMaskStabilizer:
    """Asymmetric temporal smoothing for slowly changing fixed-camera masks.

    New pixels accumulate slowly before becoming visible. Existing pixels decay
    much more slowly and are rendered with a soft opacity while disappearing.
    This suppresses both whole-region flashes and rapid boundary breathing.
    """

    def __init__(
        self,
        *,
        min_area: int = 4800,
        rise_alpha: float = 0.12,
        fall_alpha: float = 0.04,
        on_threshold: float = 0.58,
        off_threshold: float = 0.18,
        close_kernel: int = 21,
        soft_floor: float = 0.45,
    ) -> None:
        if not 0.0 < off_threshold < on_threshold < 1.0:
            raise ValueError("Expected 0 < off_threshold < on_threshold < 1")
        self.min_area = max(1, int(min_area))
        self.rise_alpha = float(np.clip(rise_alpha, 0.001, 1.0))
        self.fall_alpha = float(np.clip(fall_alpha, 0.001, 1.0))
        self.on_threshold = float(on_threshold)
        self.off_threshold = float(off_threshold)
        self.close_kernel = max(1, int(close_kernel))
        self.soft_floor = float(np.clip(soft_floor, 0.0, 1.0))
        self.score: np.ndarray | None = None
        self.active: np.ndarray | None = None

    def reset(self) -> None:
        self.score = None
        self.active = None

    def update(self, mask: np.ndarray) -> np.ndarray:
        cleaned = cleanup_flood_mask(
            mask,
            min_area=self.min_area,
            close_kernel=self.close_kernel,
            fill_holes=True,
        )
        current = (cleaned > 0).astype(np.float32)
        if self.score is None or self.score.shape != current.shape:
            self.score = np.zeros_like(current, dtype=np.float32)
            self.active = np.zeros_like(current, dtype=bool)

        assert self.score is not None
        assert self.active is not None
        rising = self.score + (1.0 - self.score) * self.rise_alpha
        falling = self.score * (1.0 - self.fall_alpha)
        self.score = np.where(current > 0.0, rising, falling).astype(np.float32)

        turn_on = self.score >= self.on_threshold
        keep_on = self.active & (self.score >= self.off_threshold)
        active_mask = np.where(turn_on | keep_on, 255, 0).astype(np.uint8)
        active_mask = cleanup_flood_mask(
            active_mask,
            min_area=self.min_area,
            close_kernel=self.close_kernel,
            fill_holes=True,
        )
        self.active = active_mask > 0

        # Fade retained pixels instead of switching the overlay off in one frame.
        opacity = np.clip(
            (self.score - self.off_threshold) / (1.0 - self.off_threshold),
            0.0,
            1.0,
        )
        opacity = np.where(
            self.active,
            np.maximum(opacity, self.soft_floor),
            0.0,
        )
        return np.rint(opacity * 255.0).astype(np.uint8)


def warp_mask_farneback(
    source_frame: np.ndarray,
    target_frame: np.ndarray,
    source_mask: np.ndarray,
    *,
    scale: float = 0.25,
) -> np.ndarray:
    scale = float(np.clip(scale, 0.1, 1.0))
    height, width = target_frame.shape[:2]
    small_size = (
        max(32, int(round(width * scale))),
        max(32, int(round(height * scale))),
    )
    source_small = cv2.resize(source_frame, small_size, interpolation=cv2.INTER_AREA)
    target_small = cv2.resize(target_frame, small_size, interpolation=cv2.INTER_AREA)
    mask_small = cv2.resize(source_mask, small_size, interpolation=cv2.INTER_NEAREST)
    source_gray = cv2.cvtColor(source_small, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(target_small, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        target_gray,
        source_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=25,
        iterations=3,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    )
    small_height, small_width = target_gray.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(small_width, dtype=np.float32),
        np.arange(small_height, dtype=np.float32),
    )
    warped_small = cv2.remap(
        mask_small,
        grid_x + flow[:, :, 0],
        grid_y + flow[:, :, 1],
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped = cv2.resize(warped_small, (width, height), interpolation=cv2.INTER_NEAREST)
    return np.where(warped > 127, 255, 0).astype(np.uint8)


class ShortFlowFilter:
    def __init__(self, *, min_area: int = 4800, hold_frames: int = 5) -> None:
        self.min_area = max(1, int(min_area))
        self.hold_frames = max(0, int(hold_frames))
        self.previous_frame: np.ndarray | None = None
        self.previous_mask: np.ndarray | None = None
        self.misses = 0

    def update(self, frame: np.ndarray, current_mask: np.ndarray) -> np.ndarray:
        if self.previous_frame is None or self.previous_mask is None:
            output = current_mask.copy()
        else:
            warped = warp_mask_farneback(
                self.previous_frame,
                frame,
                self.previous_mask,
            )
            if cv2.countNonZero(current_mask) > 0:
                support_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
                nearby = cv2.dilate(current_mask, support_kernel)
                support = cv2.bitwise_and(warped, nearby)
                output = cv2.bitwise_or(current_mask, support)
                self.misses = 0
            elif self.misses < self.hold_frames:
                output = warped
                self.misses += 1
            else:
                output = current_mask.copy()
        output = cleanup_flood_mask(output, min_area=self.min_area)
        self.previous_frame = frame.copy()
        self.previous_mask = output.copy()
        return output


class DetectorSeededVOSMemory:
    """A portable detector-keyframe VOS proxy for comparing the architecture."""

    def __init__(
        self,
        *,
        min_area: int = 4800,
        keyframe_interval: int = 15,
        max_memory_frames: int = 30,
    ) -> None:
        self.min_area = max(1, int(min_area))
        self.keyframe_interval = max(1, int(keyframe_interval))
        self.max_memory_frames = max(1, int(max_memory_frames))
        self.previous_frame: np.ndarray | None = None
        self.memory_mask: np.ndarray | None = None
        self.frames_without_seed = 0

    def update(self, frame: np.ndarray, detector_mask: np.ndarray, frame_index: int) -> np.ndarray:
        warped = None
        if self.previous_frame is not None and self.memory_mask is not None:
            warped = warp_mask_farneback(
                self.previous_frame,
                frame,
                self.memory_mask,
            )

        is_keyframe = frame_index % self.keyframe_interval == 0
        if self.memory_mask is None:
            output = detector_mask.copy()
            self.frames_without_seed = 0 if cv2.countNonZero(output) else 1
        elif is_keyframe and cv2.countNonZero(detector_mask) > 0:
            if warped is None:
                output = detector_mask.copy()
            else:
                support_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
                nearby = cv2.dilate(detector_mask, support_kernel)
                output = cv2.bitwise_or(detector_mask, cv2.bitwise_and(warped, nearby))
            self.frames_without_seed = 0
        elif warped is not None and self.frames_without_seed < self.max_memory_frames:
            output = warped
            self.frames_without_seed += 1
        else:
            output = detector_mask.copy()
            self.frames_without_seed += 1

        output = cleanup_flood_mask(output, min_area=self.min_area)
        self.previous_frame = frame.copy()
        self.memory_mask = output.copy()
        return output


class FloodNetSegFormer:
    def __init__(
        self,
        model_name: str,
        processor_name: str,
        *,
        threshold: float = 0.16,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(
            processor_name,
            local_files_only=True,
        )
        self.model = AutoModelForSemanticSegmentation.from_pretrained(
            model_name,
            local_files_only=True,
        )
        self.model.eval()
        self.threshold = float(np.clip(threshold, 0.01, 0.99))
        id2label = {
            int(key): str(value).strip().lower()
            for key, value in self.model.config.id2label.items()
        }
        wanted = {"road flooded", "water", "pool"}
        self.keep_ids = [idx for idx, label in id2label.items() if label in wanted]
        if not self.keep_ids:
            raise RuntimeError(f"FloodNet model has no expected labels: {id2label}")

    def predict(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from PIL import Image

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            probabilities = self.torch.softmax(logits, dim=1)[:, self.keep_ids].sum(dim=1, keepdim=True)
            probabilities = self.torch.nn.functional.interpolate(
                probabilities,
                size=frame.shape[:2],
                mode="bilinear",
                align_corners=False,
            )
        score = probabilities[0, 0].detach().cpu().numpy().astype(np.float32)
        mask = np.where(score >= self.threshold, 255, 0).astype(np.uint8)
        return mask, score


@dataclass
class FeatureContext:
    hsv: np.ndarray
    lab: np.ndarray
    gray: np.ndarray
    gradient: np.ndarray

    @classmethod
    def from_frame(cls, frame: np.ndarray) -> "FeatureContext":
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gradient = cv2.magnitude(gx, gy)
        return cls(hsv=hsv, lab=lab, gray=gray, gradient=gradient)


def component_features(context: FeatureContext, mask: np.ndarray) -> np.ndarray:
    selected = mask > 0
    height, width = mask.shape
    area = int(selected.sum())
    if area == 0:
        return np.zeros(48, dtype=np.float32)

    features: list[float] = []
    for image in (context.hsv, context.lab):
        for channel in range(3):
            values = image[:, :, channel][selected].astype(np.float32)
            features.extend(
                [
                    float(values.mean()),
                    float(values.std()),
                    float(np.percentile(values, 10)),
                    float(np.percentile(values, 50)),
                    float(np.percentile(values, 90)),
                ]
            )

    gray_values = context.gray[selected].astype(np.float32)
    gradient_values = context.gradient[selected].astype(np.float32)
    features.extend(
        [
            float(gray_values.mean()),
            float(gray_values.std()),
            float(gradient_values.mean()),
            float(gradient_values.std()),
        ]
    )

    ys, xs = np.where(selected)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bbox_area = max(1, (x1 - x0) * (y1 - y0))
    features.extend(
        [
            area / float(height * width),
            (x1 - x0) / float(width),
            (y1 - y0) / float(height),
            (x1 - x0) / float(max(1, y1 - y0)),
            area / float(bbox_area),
            float(xs.mean()) / width,
            float(ys.mean()) / height,
            float(x0 == 0 or y0 == 0 or x1 == width or y1 == height),
        ]
    )

    hue = context.hsv[:, :, 0][selected]
    saturation = context.hsv[:, :, 1][selected]
    value = context.hsv[:, :, 2][selected]
    features.extend(
        [
            float(np.mean((hue >= 5) & (hue <= 50))),
            float(np.mean(saturation <= 80)),
            float(np.mean(value >= 210)),
            float(np.mean(value <= 45)),
            float(np.mean(gradient_values <= 20)),
            float(np.mean(context.lab[:, :, 2][selected] >= 126)),
        ]
    )
    return np.asarray(features, dtype=np.float32)


def load_yolo_polygon_mask(label_path: Path, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    mask = np.zeros(shape, dtype=np.uint8)
    if not label_path.exists():
        return mask
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        coords = [float(value) for value in parts[1:]]
        points = np.asarray(
            [
                (int(round(x * width)), int(round(y * height)))
                for x, y in zip(coords[0::2], coords[1::2])
            ],
            dtype=np.int32,
        )
        if len(points) >= 3:
            cv2.fillPoly(mask, [points], 255)
    return mask


def grid_negative_masks(gt_mask: np.ndarray, limit: int, rng: np.random.Generator) -> list[np.ndarray]:
    height, width = gt_mask.shape
    cells = [(row, col) for row in range(3) for col in range(4)]
    rng.shuffle(cells)
    negatives: list[np.ndarray] = []
    for row, col in cells:
        x0 = int(col * width / 4)
        x1 = int((col + 1) * width / 4)
        y0 = int(row * height / 3)
        y1 = int((row + 1) * height / 3)
        cell = gt_mask[y0:y1, x0:x1]
        if cell.size == 0 or float(np.mean(cell > 0)) > 0.03:
            continue
        candidate = np.zeros_like(gt_mask)
        inset_x = max(2, (x1 - x0) // 12)
        inset_y = max(2, (y1 - y0) // 12)
        cv2.rectangle(
            candidate,
            (x0 + inset_x, y0 + inset_y),
            (x1 - inset_x, y1 - inset_y),
            255,
            -1,
        )
        negatives.append(candidate)
        if len(negatives) >= limit:
            break
    return negatives


class FloodComponentVerifier:
    def __init__(self, model) -> None:
        self.model = model

    @classmethod
    def load(cls, path: Path) -> "FloodComponentVerifier":
        return cls(cv2.ml.RTrees_load(str(path)))

    @classmethod
    def train_from_dataset(
        cls,
        dataset_dir: Path,
        output_path: Path,
        *,
        max_images: int = 320,
        seed: int = 17,
    ) -> tuple["FloodComponentVerifier", dict]:
        image_dir = dataset_dir / "images" / "train"
        label_dir = dataset_dir / "labels" / "train"
        image_paths = sorted(
            path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        originals = [path for path in image_paths if "__aug_" not in path.stem]
        augmented = [path for path in image_paths if "__aug_" in path.stem]
        selected = originals[:max_images]
        if len(selected) < max_images:
            step = max(1, len(augmented) // max(1, max_images - len(selected)))
            selected.extend(augmented[::step][: max_images - len(selected)])

        rng = np.random.default_rng(seed)
        positive_features: list[np.ndarray] = []
        negative_features: list[np.ndarray] = []
        for image_path in selected:
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue
            gt_mask = load_yolo_polygon_mask(label_dir / f"{image_path.stem}.txt", frame.shape[:2])
            context = FeatureContext.from_frame(frame)
            min_area = max(100, int(frame.shape[0] * frame.shape[1] * 0.00025))
            for component in connected_masks(gt_mask, min_area):
                positive_features.append(component_features(context, component))
            negative_limit = 4 if cv2.countNonZero(gt_mask) == 0 else 2
            for negative in grid_negative_masks(gt_mask, negative_limit, rng):
                negative_features.append(component_features(context, negative))

        if not positive_features or not negative_features:
            raise RuntimeError(
                f"Verifier training needs positive and negative samples: "
                f"positive={len(positive_features)}, negative={len(negative_features)}"
            )
        rng.shuffle(positive_features)
        rng.shuffle(negative_features)
        sample_count = min(len(positive_features), len(negative_features))
        positive_features = positive_features[:sample_count]
        negative_features = negative_features[:sample_count]
        samples = np.vstack(positive_features + negative_features).astype(np.float32)
        labels = np.asarray(
            [1] * len(positive_features) + [0] * len(negative_features),
            dtype=np.int32,
        )
        order = rng.permutation(len(labels))
        samples = samples[order]
        labels = labels[order]

        model = cv2.ml.RTrees_create()
        model.setMaxDepth(14)
        model.setMinSampleCount(4)
        model.setRegressionAccuracy(0.0)
        model.setUseSurrogates(False)
        model.setMaxCategories(2)
        model.setCalculateVarImportance(True)
        model.setActiveVarCount(0)
        model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 180, 0.0))
        model.train(samples, cv2.ml.ROW_SAMPLE, labels)
        predicted = model.predict(samples)[1].reshape(-1).astype(np.int32)
        accuracy = float(np.mean(predicted == labels))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(output_path))
        metadata = {
            "dataset": str(dataset_dir.resolve()),
            "images_used": len(selected),
            "positive_samples": len(positive_features),
            "negative_samples": len(negative_features),
            "training_accuracy": round(accuracy, 4),
            "feature_count": int(samples.shape[1]),
            "note": "Prototype component verifier; evaluate on held-out hard false positives before deployment.",
        }
        output_path.with_suffix(".json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return cls(model), metadata

    def predict(self, frame: np.ndarray, mask: np.ndarray) -> bool:
        context = FeatureContext.from_frame(frame)
        features = component_features(context, mask).reshape(1, -1)
        prediction = int(round(float(self.model.predict(features)[1][0, 0])))
        return prediction == 1

    def filter_mask(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        confidence_map: np.ndarray,
        *,
        min_area: int = 4800,
        high_conf_override: float = 0.58,
    ) -> np.ndarray:
        output = np.zeros_like(mask)
        context = FeatureContext.from_frame(frame)
        for component in connected_masks(mask, min_area):
            component_conf = (
                float(confidence_map[component > 0].max())
                if np.any(component > 0)
                else 0.0
            )
            features = component_features(context, component).reshape(1, -1)
            prediction = int(round(float(self.model.predict(features)[1][0, 0])))
            if prediction == 1 or component_conf >= high_conf_override:
                output[component > 0] = 255
        return cleanup_flood_mask(output, min_area=min_area)
