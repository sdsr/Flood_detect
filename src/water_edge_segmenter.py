from __future__ import annotations

import base64
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np


ColorBGR = tuple[int, int, int]
Roi = tuple[float, float, float, float]
Point = tuple[float, float]
Polygon = tuple[Point, ...]


@dataclass(frozen=True)
class EdgeConfig:
    backend: str = "heuristic"
    roi: Optional[Roi] = None
    water_color: ColorBGR = (255, 255, 0)
    muddy_color: ColorBGR = (0, 170, 255)
    line_thickness: int = 3
    draw_edges: bool = True
    mask_alpha: float = 0.16
    edge_mode: str = "layers"
    edge_color: Optional[ColorBGR] = None
    edge_smooth_ratio: float = 0.0025
    edge_curve_iterations: int = 0
    edge_bridge_pixels: int = 0
    edge_keep_largest: int = 0
    edge_fill_holes: bool = False
    temporal_mode: str = "ema"
    temporal_alpha: float = 1.0
    temporal_threshold: float = 0.5
    temporal_window: int = 5
    temporal_votes: int = 3
    temporal_hold_frames: int = 4
    calm_rise_alpha: float = 0.12
    calm_fall_alpha: float = 0.04
    calm_on_threshold: float = 0.58
    calm_off_threshold: float = 0.18
    calm_close_kernel: int = 21
    calm_soft_floor: float = 0.45
    process_scale: float = 1.0
    suppress_roi_border_edges: bool = True
    min_area: int = 800
    max_component_aspect: float = 0.0
    morph_kernel: int = 9
    mask_open_kernel: int = -1
    mask_close_kernel: int = -1
    mask_erode_kernel: int = 0
    mask_dilate_kernel: int = 0
    mask_fill_holes: bool = False
    mask_edge_snap_pixels: int = 0
    mask_edge_snap_left_pixels: int = -1
    border_margin: int = 6
    sat_max: int = 95
    value_percentile: float = 58.0
    min_value: int = 45
    max_value: int = 235
    texture_std_max: float = 24.0
    muddy_water_enabled: bool = True
    muddy_hue_min: int = 8
    muddy_hue_max: int = 42
    muddy_sat_min: int = 22
    muddy_sat_max: int = 175
    muddy_value_min: int = 55
    muddy_value_max: int = 225
    muddy_texture_std_max: float = 34.0
    muddy_loose: bool = False
    muddy_expand_pixels: int = 0
    yolo_conf: float = 0.35
    yolo_imgsz: int = 640
    yolo_device: str = "cpu"
    yolo_classes: Optional[tuple[str, ...]] = None
    hybrid_muddy: bool = False
    surface_polygons: Optional[tuple[Polygon, ...]] = None
    suppress_surface_border_edges: bool = True
    roboflow_api_key: Optional[str] = None
    roboflow_endpoint: str = "river-flood-detection/5"
    roboflow_api_url: str = "https://serverless.roboflow.com"
    roboflow_confidence: float = 0.25
    roboflow_overlap: int = 30
    roboflow_mask_mode: str = "all"


@dataclass(frozen=True)
class SegmentationMasks:
    regular: np.ndarray
    muddy: np.ndarray

    @property
    def combined(self) -> np.ndarray:
        return cv2.bitwise_or(self.regular, self.muddy)


class WaterEdgeSegmenter:
    def __init__(self, config: EdgeConfig, model_path: Optional[str] = None) -> None:
        self.config = config
        self.model = None
        self.model_names: dict[int, str] = {}
        self._surface_mask_shape: Optional[tuple[int, int]] = None
        self._surface_mask: Optional[np.ndarray] = None
        self._temporal_regular: Optional[np.ndarray] = None
        self._temporal_muddy: Optional[np.ndarray] = None
        self._temporal_history_regular: deque[np.ndarray] = deque(
            maxlen=max(1, int(config.temporal_window))
        )
        self._temporal_history_muddy: deque[np.ndarray] = deque(
            maxlen=max(1, int(config.temporal_window))
        )
        self._temporal_active_regular: Optional[np.ndarray] = None
        self._temporal_active_muddy: Optional[np.ndarray] = None
        self._temporal_misses_regular: Optional[np.ndarray] = None
        self._temporal_misses_muddy: Optional[np.ndarray] = None
        self._calm_score_regular: Optional[np.ndarray] = None
        self._calm_score_muddy: Optional[np.ndarray] = None
        self._calm_active_regular: Optional[np.ndarray] = None
        self._calm_active_muddy: Optional[np.ndarray] = None
        self.temporal_mode = config.temporal_mode.lower().strip()
        if self.temporal_mode not in {"none", "ema", "stable", "calm"}:
            raise ValueError("--temporal-mode must be 'none', 'ema', 'stable', or 'calm'")
        backend = config.backend.lower().strip()
        if backend in {"yolo11", "yolo26"}:
            backend = "yolo"
        if backend == "river":
            backend = "roboflow"
        if backend not in {"heuristic", "yolo", "roboflow"}:
            raise ValueError(
                "backend must be 'heuristic', 'yolo', 'yolo11', 'yolo26', 'roboflow', or 'river'"
            )
        self.backend = backend
        self.edge_mode = config.edge_mode.lower().strip()
        if self.edge_mode not in {"layers", "combined"}:
            raise ValueError("--edge-mode must be 'layers' or 'combined'")
        self.roboflow_mask_mode = config.roboflow_mask_mode.lower().strip()
        if self.roboflow_mask_mode not in {"all", "muddy-priority", "muddy-only"}:
            raise ValueError("--roboflow-mask-mode must be 'all', 'muddy-priority', or 'muddy-only'")
        if self.backend == "yolo":
            if not model_path:
                raise ValueError("--seg-model is required when --backend yolo is used")
            path = Path(model_path)
            if not path.exists():
                raise FileNotFoundError(f"Segmentation model not found: {path}")
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "YOLO backend requires ultralytics. Install with: "
                    ".\\.venv\\Scripts\\python.exe -m pip install -r .\\requirements-yolo.txt"
                ) from exc
            self.model = YOLO(str(path))
            names = getattr(self.model, "names", {}) or {}
            self.model_names = {int(k): str(v).lower() for k, v in names.items()}
        if self.backend == "roboflow":
            if not (self.config.roboflow_api_key or os.getenv("ROBOFLOW_API_KEY")):
                raise ValueError("Roboflow backend requires --roboflow-api-key or ROBOFLOW_API_KEY")
            try:
                import requests  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "Roboflow backend requires requests. Install with: "
                    ".\\.venv\\Scripts\\python.exe -m pip install -r .\\requirements-yolo.txt"
                ) from exc

    def segment_layers(self, frame: np.ndarray) -> SegmentationMasks:
        x0, y0, x1, y1 = roi_to_pixels(frame.shape, self.config.roi)
        roi_frame = frame[y0:y1, x0:x1]
        if roi_frame.size == 0:
            empty = np.zeros(frame.shape[:2], dtype=np.uint8)
            return SegmentationMasks(regular=empty, muddy=empty)
        segment_frame = resize_for_processing(roi_frame, self.config.process_scale)

        if self.backend == "yolo":
            regular_roi, muddy_roi = self._segment_yolo(segment_frame)
            if self.config.hybrid_muddy:
                _, heuristic_muddy = self._segment_heuristic_layers(segment_frame)
                muddy_roi = cv2.bitwise_or(muddy_roi, heuristic_muddy)
        elif self.backend == "roboflow":
            regular_roi, muddy_roi = self._segment_roboflow(segment_frame)
        else:
            regular_roi, muddy_roi = self._segment_heuristic_layers(segment_frame)

        process_ratio = regular_roi.shape[1] / max(1, roi_frame.shape[1])

        surface_mask = self._surface_mask_for_shape(frame.shape)
        if surface_mask is not None:
            surface_roi_mask = surface_mask[y0:y1, x0:x1]
            if surface_roi_mask.shape[:2] != regular_roi.shape[:2]:
                surface_roi_mask = cv2.resize(
                    surface_roi_mask,
                    (regular_roi.shape[1], regular_roi.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            regular_roi = cv2.bitwise_and(regular_roi, surface_roi_mask)
            muddy_roi = cv2.bitwise_and(muddy_roi, surface_roi_mask)

        min_area = max(1, int(round(self.config.min_area * process_ratio * process_ratio)))
        kernel_size = max(1, int(round(self.config.morph_kernel * process_ratio)))
        mask_open_kernel = scale_optional_kernel(self.config.mask_open_kernel, process_ratio)
        mask_close_kernel = scale_optional_kernel(self.config.mask_close_kernel, process_ratio)
        mask_erode_kernel = scale_kernel(self.config.mask_erode_kernel, process_ratio)
        mask_dilate_kernel = scale_kernel(self.config.mask_dilate_kernel, process_ratio)
        mask_edge_snap_pixels = max(
            0,
            int(round(self.config.mask_edge_snap_pixels * process_ratio)),
        )
        mask_edge_snap_left_pixels = (
            None
            if self.config.mask_edge_snap_left_pixels < 0
            else max(
                0,
                int(round(self.config.mask_edge_snap_left_pixels * process_ratio)),
            )
        )
        border_margin = max(0, int(round(self.config.border_margin * process_ratio)))
        regular_roi = postprocess_mask(
            regular_roi,
            min_area=min_area,
            kernel_size=kernel_size,
            open_kernel_size=mask_open_kernel,
            close_kernel_size=mask_close_kernel,
            erode_kernel_size=mask_erode_kernel,
            dilate_kernel_size=mask_dilate_kernel,
            fill_holes=self.config.mask_fill_holes,
            edge_snap_pixels=mask_edge_snap_pixels,
            edge_snap_left_pixels=mask_edge_snap_left_pixels,
            border_margin=border_margin,
            max_component_aspect=self.config.max_component_aspect,
        )
        muddy_roi = postprocess_mask(
            muddy_roi,
            min_area=min_area,
            kernel_size=kernel_size,
            open_kernel_size=mask_open_kernel,
            close_kernel_size=mask_close_kernel,
            erode_kernel_size=mask_erode_kernel,
            dilate_kernel_size=mask_dilate_kernel,
            fill_holes=self.config.mask_fill_holes,
            edge_snap_pixels=mask_edge_snap_pixels,
            edge_snap_left_pixels=mask_edge_snap_left_pixels,
            border_margin=border_margin,
            max_component_aspect=self.config.max_component_aspect,
        )
        # Muddy water gets priority where the two rules overlap, so the overlay
        # stays visually meaningful instead of collapsing back into one color.
        regular_roi[muddy_roi > 0] = 0

        if regular_roi.shape[:2] != roi_frame.shape[:2]:
            regular_roi = cv2.resize(
                regular_roi,
                (roi_frame.shape[1], roi_frame.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            muddy_roi = cv2.resize(
                muddy_roi,
                (roi_frame.shape[1], roi_frame.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        regular = np.zeros(frame.shape[:2], dtype=np.uint8)
        muddy = np.zeros(frame.shape[:2], dtype=np.uint8)
        regular[y0:y1, x0:x1] = regular_roi
        muddy[y0:y1, x0:x1] = muddy_roi
        regular, muddy = self._apply_temporal_smoothing(regular, muddy)
        return SegmentationMasks(regular=regular, muddy=muddy)

    def reset_temporal(self) -> None:
        self._temporal_regular = None
        self._temporal_muddy = None
        self._temporal_history_regular.clear()
        self._temporal_history_muddy.clear()
        self._temporal_active_regular = None
        self._temporal_active_muddy = None
        self._temporal_misses_regular = None
        self._temporal_misses_muddy = None
        self._calm_score_regular = None
        self._calm_score_muddy = None
        self._calm_active_regular = None
        self._calm_active_muddy = None

    def _apply_temporal_smoothing(
        self,
        regular: np.ndarray,
        muddy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.temporal_mode == "none":
            return regular, muddy
        if self.temporal_mode == "stable":
            regular = self._stabilize_one_mask(regular, "regular")
            muddy = self._stabilize_one_mask(muddy, "muddy")
            regular[muddy > 0] = 0
            return regular, muddy
        if self.temporal_mode == "calm":
            regular = self._calm_one_mask(regular, "regular")
            muddy = self._calm_one_mask(muddy, "muddy")
            regular[muddy > 0] = 0
            return regular, muddy

        alpha = float(np.clip(self.config.temporal_alpha, 0.0, 1.0))
        if alpha >= 0.999:
            return regular, muddy

        regular = self._smooth_one_mask(regular, "_temporal_regular", alpha)
        muddy = self._smooth_one_mask(muddy, "_temporal_muddy", alpha)
        regular[muddy > 0] = 0
        return regular, muddy

    def _smooth_one_mask(self, mask: np.ndarray, attr_name: str, alpha: float) -> np.ndarray:
        current = (mask > 0).astype(np.float32)
        previous = getattr(self, attr_name)
        if previous is None or previous.shape != current.shape:
            setattr(self, attr_name, current)
            return mask

        score = previous * (1.0 - alpha) + current * alpha
        setattr(self, attr_name, score)
        threshold = float(np.clip(self.config.temporal_threshold, 0.01, 0.99))
        return (score >= threshold).astype(np.uint8) * 255

    def _stabilize_one_mask(self, mask: np.ndarray, layer: str) -> np.ndarray:
        current = (mask > 0).astype(np.uint8)
        history_attr = f"_temporal_history_{layer}"
        active_attr = f"_temporal_active_{layer}"
        misses_attr = f"_temporal_misses_{layer}"
        history: deque[np.ndarray] = getattr(self, history_attr)
        active = getattr(self, active_attr)
        misses = getattr(self, misses_attr)

        if active is not None and active.shape != current.shape:
            history.clear()
            active = None
            misses = None

        history.append(current)
        votes_required = max(
            1,
            min(
                int(self.config.temporal_votes),
                max(1, int(self.config.temporal_window)),
            ),
        )
        if len(history) < votes_required:
            candidate = np.zeros_like(current, dtype=bool)
        else:
            vote_count = np.zeros_like(current, dtype=np.uint16)
            for item in history:
                vote_count += item
            candidate = vote_count >= votes_required

        if active is None or misses is None:
            active = candidate.copy()
            misses = np.zeros_like(current, dtype=np.uint8)
        else:
            misses[candidate] = 0
            missing = active & ~candidate
            if np.any(missing):
                misses[missing] = np.minimum(
                    misses[missing].astype(np.uint16) + 1,
                    255,
                ).astype(np.uint8)
            hold_frames = max(0, min(255, int(self.config.temporal_hold_frames)))
            active = candidate | (missing & (misses <= hold_frames))
            misses[~active] = 0

        setattr(self, active_attr, active)
        setattr(self, misses_attr, misses)
        return active.astype(np.uint8) * 255

    def _calm_one_mask(self, mask: np.ndarray, layer: str) -> np.ndarray:
        score_attr = f"_calm_score_{layer}"
        active_attr = f"_calm_active_{layer}"
        score = getattr(self, score_attr)
        active = getattr(self, active_attr)

        current = np.where(mask > 0, 255, 0).astype(np.uint8)
        close_size = max(0, int(self.config.calm_close_kernel))
        if close_size > 1:
            current = cv2.morphologyEx(
                current,
                cv2.MORPH_CLOSE,
                odd_ellipse_kernel(close_size),
            )
        current_float = (current > 0).astype(np.float32)
        if score is None or score.shape != current_float.shape:
            score = np.zeros_like(current_float, dtype=np.float32)
            active = np.zeros_like(current_float, dtype=bool)

        rise = float(np.clip(self.config.calm_rise_alpha, 0.001, 1.0))
        fall = float(np.clip(self.config.calm_fall_alpha, 0.001, 1.0))
        rising = score + (1.0 - score) * rise
        falling = score * (1.0 - fall)
        score = np.where(current_float > 0, rising, falling).astype(np.float32)

        on_threshold = float(np.clip(self.config.calm_on_threshold, 0.01, 0.99))
        off_threshold = float(
            np.clip(self.config.calm_off_threshold, 0.0, on_threshold - 0.001)
        )
        active = (score >= on_threshold) | (active & (score >= off_threshold))
        soft_floor = float(np.clip(self.config.calm_soft_floor, 0.0, 1.0))
        denominator = max(0.001, 1.0 - off_threshold)
        opacity = np.clip((score - off_threshold) / denominator, 0.0, 1.0)
        opacity = np.where(active, np.maximum(opacity, soft_floor), 0.0)

        setattr(self, score_attr, score)
        setattr(self, active_attr, active)
        return np.rint(opacity * 255.0).astype(np.uint8)

    def segment(self, frame: np.ndarray) -> np.ndarray:
        return self.segment_layers(frame).combined

    def draw(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        masks = self.segment_layers(frame)
        mask = masks.combined
        edge_mask = prepare_edge_mask(mask, self.config)
        contours = contours_from_mask(
            edge_mask,
            self.config.min_area,
            self.config.edge_smooth_ratio,
            self.config.edge_curve_iterations,
        )
        output = frame.copy()
        if self.config.mask_alpha > 0:
            output = blend_mask(
                output,
                masks.regular,
                self.config.water_color,
                self.config.mask_alpha * 0.55,
            )
            output = blend_mask(
                output,
                masks.muddy,
                self.config.muddy_color,
                self.config.mask_alpha * 0.55,
            )
        if self.config.draw_edges:
            if self.edge_mode == "combined":
                self._draw_layer_edges(
                    output,
                    frame.shape[:2],
                    edge_mask,
                    self.config.edge_color or self.config.muddy_color,
                )
            else:
                self._draw_layer_edges(output, frame.shape[:2], masks.regular, self.config.water_color)
                self._draw_layer_edges(output, frame.shape[:2], masks.muddy, self.config.muddy_color)
        return output, mask, contours

    def _draw_layer_edges(
        self,
        output: np.ndarray,
        shape: tuple[int, int],
        mask: np.ndarray,
        color: ColorBGR,
    ) -> None:
        mask = prepare_edge_mask(mask, self.config)
        contours = contours_from_mask(
            mask,
            self.config.min_area,
            self.config.edge_smooth_ratio,
            self.config.edge_curve_iterations,
        )
        if not contours:
            return
        should_suppress_surface = (
            self.config.suppress_surface_border_edges
            and self.config.surface_polygons is not None
        )
        if (self.config.suppress_roi_border_edges and self.config.roi is not None) or should_suppress_surface:
            edge_mask = edge_mask_from_contours(shape, contours, self.config.line_thickness)
            margin = max(self.config.border_margin * 3, self.config.line_thickness * 4)
            if self.config.suppress_roi_border_edges and self.config.roi is not None:
                x0, y0, x1, y1 = roi_to_pixels(output.shape, self.config.roi)
                edge_mask[y0:y0 + margin, x0:x1] = 0
                edge_mask[y1 - margin:y1, x0:x1] = 0
                edge_mask[y0:y1, x0:x0 + margin] = 0
                edge_mask[y0:y1, x1 - margin:x1] = 0
            if should_suppress_surface:
                surface_mask = self._surface_mask_for_shape(shape)
                if surface_mask is not None:
                    edge_mask[surface_border_mask(surface_mask, margin) > 0] = 0
            output[edge_mask > 0] = color
            return
        cv2.polylines(
            output,
            contours,
            isClosed=True,
            color=color,
            thickness=self.config.line_thickness,
            lineType=cv2.LINE_AA,
        )

    def _segment_heuristic(self, roi_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        blurred = cv2.bilateralFilter(roi_frame, 7, 45, 45)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        value_threshold = max(
            self.config.min_value,
            int(np.percentile(value, self.config.value_percentile)),
        )

        gray_f = gray.astype(np.float32)
        mean = cv2.blur(gray_f, (13, 13))
        mean_sq = cv2.blur(gray_f * gray_f, (13, 13))
        local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))

        low_saturation = saturation <= self.config.sat_max
        reflective_or_bright = value >= value_threshold
        not_white_marking = value <= self.config.max_value
        smooth_surface = local_std <= self.config.texture_std_max
        reflective_water = low_saturation & reflective_or_bright & not_white_marking & smooth_surface

        if self.config.muddy_water_enabled:
            muddy_hue = (hue >= self.config.muddy_hue_min) & (hue <= self.config.muddy_hue_max)
            muddy_saturation = (
                (saturation >= self.config.muddy_sat_min)
                & (saturation <= self.config.muddy_sat_max)
            )
            muddy_value = (
                (value >= self.config.muddy_value_min)
                & (value <= self.config.muddy_value_max)
            )
            muddy_smooth = local_std <= self.config.muddy_texture_std_max
            muddy_water = muddy_hue & muddy_saturation & muddy_value & muddy_smooth
        else:
            muddy_water = np.zeros_like(reflective_water, dtype=bool)

        return reflective_water.astype(np.uint8) * 255, muddy_water.astype(np.uint8) * 255

    def _segment_heuristic_layers(self, roi_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        regular, muddy = self._segment_heuristic(roi_frame)
        if self.config.muddy_loose:
            muddy = cv2.bitwise_or(muddy, self._segment_loose_muddy(roi_frame))
        return regular, muddy

    def _segment_yolo(self, roi_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.model is not None
        results = self.model.predict(
            source=roi_frame,
            imgsz=self.config.yolo_imgsz,
            conf=self.config.yolo_conf,
            device=self.config.yolo_device,
            verbose=False,
        )
        regular = np.zeros(roi_frame.shape[:2], dtype=np.uint8)
        muddy = np.zeros(roi_frame.shape[:2], dtype=np.uint8)
        if not results:
            return regular, muddy
        result = results[0]
        if getattr(result, "masks", None) is None or result.masks is None:
            return regular, muddy

        class_filter = normalize_class_filter(self.config.yolo_classes)
        boxes = getattr(result, "boxes", None)
        cls_values = []
        if boxes is not None and getattr(boxes, "cls", None) is not None:
            cls_values = [int(v) for v in boxes.cls.detach().cpu().numpy().tolist()]

        masks = result.masks.data.detach().cpu().numpy()
        for idx, raw_mask in enumerate(masks):
            if class_filter is not None:
                cls_id = cls_values[idx] if idx < len(cls_values) else None
                cls_name = self.model_names.get(cls_id, "") if cls_id is not None else ""
                if str(cls_id) not in class_filter and cls_name not in class_filter:
                    continue
            resized = cv2.resize(raw_mask, (roi_frame.shape[1], roi_frame.shape[0]))
            cls_id = cls_values[idx] if idx < len(cls_values) else None
            cls_name = self.model_names.get(cls_id, "") if cls_id is not None else ""
            target = muddy if cls_name in {"muddy", "muddy_water", "brown_water"} else regular
            target[resized >= 0.5] = 255
        return regular, muddy

    def _segment_roboflow(self, roi_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import requests

        regular = np.zeros(roi_frame.shape[:2], dtype=np.uint8)
        muddy = np.zeros(roi_frame.shape[:2], dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", roi_frame)
        if not ok:
            return regular, muddy
        payload = base64.b64encode(encoded.tobytes()).decode("ascii")
        endpoint = self.config.roboflow_endpoint.strip("/")
        url = f"{self.config.roboflow_api_url.rstrip('/')}/{endpoint}"
        api_confidence = int(np.clip(self.config.roboflow_confidence, 0.0, 1.0) * 100)
        params = {
            "api_key": self.config.roboflow_api_key or os.getenv("ROBOFLOW_API_KEY"),
            "confidence": api_confidence,
            "overlap": int(np.clip(self.config.roboflow_overlap, 0, 100)),
        }
        try:
            response = requests.post(
                url,
                params=params,
                data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=20,
            )
            response.raise_for_status()
            response_data = response.json()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            status_text = f" status={status}" if status is not None else ""
            raise RuntimeError(
                f"Roboflow request failed for endpoint '{endpoint}'.{status_text}"
            ) from None
        except ValueError as exc:
            raise RuntimeError(
                f"Roboflow returned a non-JSON response for endpoint '{endpoint}'."
            ) from None
        predictions = response_data.get("predictions", [])
        if isinstance(predictions, dict) and predictions.get("segmentation_mask"):
            decoded_mask = decode_semantic_segmentation_mask(
                predictions["segmentation_mask"],
                size=(roi_frame.shape[1], roi_frame.shape[0]),
            )
            regular[decoded_mask > 0] = 255
            return self._apply_roboflow_mask_mode(roi_frame, regular, muddy)
        if not isinstance(predictions, list):
            return self._apply_roboflow_mask_mode(roi_frame, regular, muddy)
        for pred in predictions:
            confidence = float(pred.get("confidence", 0.0) or 0.0)
            if confidence < self.config.roboflow_confidence:
                continue
            points = pred.get("points") or []
            if len(points) < 3:
                continue
            polygon = np.array(
                [[int(point.get("x", 0)), int(point.get("y", 0))] for point in points],
                dtype=np.int32,
            )
            cls_name = str(pred.get("class", "")).lower()
            target = muddy if cls_name in {"muddy", "muddy_water", "brown_water"} else regular
            cv2.fillPoly(target, [polygon], 255)
        return self._apply_roboflow_mask_mode(roi_frame, regular, muddy)

    def _apply_roboflow_mask_mode(
        self,
        roi_frame: np.ndarray,
        regular: np.ndarray,
        muddy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.roboflow_mask_mode == "all":
            return regular, muddy

        _, heuristic_muddy = self._segment_heuristic_layers(roi_frame)
        roboflow_mask = cv2.bitwise_or(regular, muddy)
        muddy_candidate = cv2.bitwise_and(roboflow_mask, heuristic_muddy)
        if self.config.muddy_expand_pixels > 0:
            muddy_candidate = expand_mask_within(
                muddy_candidate,
                roboflow_mask,
                self.config.muddy_expand_pixels,
            )
        if self.roboflow_mask_mode == "muddy-only":
            regular = np.zeros_like(regular)
        else:
            regular = cv2.bitwise_and(roboflow_mask, cv2.bitwise_not(muddy_candidate))
        return regular, muddy_candidate

    def _segment_loose_muddy(self, roi_frame: np.ndarray) -> np.ndarray:
        blurred = cv2.bilateralFilter(roi_frame, 7, 45, 45)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        lab_a = lab[:, :, 1]
        lab_b = lab[:, :, 2]

        gray_f = gray.astype(np.float32)
        mean = cv2.blur(gray_f, (13, 13))
        mean_sq = cv2.blur(gray_f * gray_f, (13, 13))
        local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))

        hue_min = max(0, self.config.muddy_hue_min - 8)
        hue_max = min(85, self.config.muddy_hue_max + 15)
        sat_min = max(5, self.config.muddy_sat_min // 2)
        sat_max = min(240, self.config.muddy_sat_max + 45)
        value_min = max(25, self.config.muddy_value_min - 20)
        value_max = min(245, self.config.muddy_value_max + 20)
        texture_max = max(self.config.muddy_texture_std_max + 22, self.config.texture_std_max + 18)

        loose_hsv = (
            (hue >= hue_min)
            & (hue <= hue_max)
            & (saturation >= sat_min)
            & (saturation <= sat_max)
            & (value >= value_min)
            & (value <= value_max)
            & (local_std <= texture_max)
        )
        warm_lab = (
            (lab_b >= 124)
            & (lab_a >= 106)
            & (lab_a <= 158)
            & (saturation >= 8)
            & (value >= value_min)
            & (value <= value_max)
            & (local_std <= texture_max)
        )
        return (loose_hsv | warm_lab).astype(np.uint8) * 255

    def _surface_mask_for_shape(self, shape: tuple[int, ...]) -> Optional[np.ndarray]:
        if not self.config.surface_polygons:
            return None
        height, width = shape[:2]
        cache_shape = (height, width)
        if self._surface_mask_shape == cache_shape and self._surface_mask is not None:
            return self._surface_mask
        mask = np.zeros((height, width), dtype=np.uint8)
        for polygon in self.config.surface_polygons:
            if len(polygon) < 3:
                continue
            points = np.array(
                [
                    [
                        int(np.clip(x, 0.0, 1.0) * width),
                        int(np.clip(y, 0.0, 1.0) * height),
                    ]
                    for x, y in polygon
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [points], 255)
        self._surface_mask_shape = cache_shape
        self._surface_mask = mask
        return mask


def roi_to_pixels(shape: tuple[int, ...], roi: Optional[Roi]) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    if roi is None:
        return 0, 0, width, height
    x0, y0, x1, y1 = roi
    x0_i = int(np.clip(x0, 0.0, 1.0) * width)
    y0_i = int(np.clip(y0, 0.0, 1.0) * height)
    x1_i = int(np.clip(x1, 0.0, 1.0) * width)
    y1_i = int(np.clip(y1, 0.0, 1.0) * height)
    if x1_i <= x0_i or y1_i <= y0_i:
        raise ValueError("ROI must satisfy x0 < x1 and y0 < y1")
    return x0_i, y0_i, x1_i, y1_i


def postprocess_mask(
    mask: np.ndarray,
    min_area: int,
    kernel_size: int,
    border_margin: int,
    open_kernel_size: Optional[int] = None,
    close_kernel_size: Optional[int] = None,
    erode_kernel_size: int = 0,
    dilate_kernel_size: int = 0,
    fill_holes: bool = False,
    edge_snap_pixels: int = 0,
    edge_snap_left_pixels: Optional[int] = None,
    max_component_aspect: float = 0.0,
) -> np.ndarray:
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    if border_margin > 0:
        mask[:border_margin, :] = 0
        mask[-border_margin:, :] = 0
        mask[:, :border_margin] = 0
        mask[:, -border_margin:] = 0
    # Each unspecified operation inherits the legacy kernel independently.
    # Zero explicitly disables that operation; overriding close must not also
    # turn off the default opening (and vice versa).
    opening = kernel_size if open_kernel_size is None else open_kernel_size
    closing = kernel_size if close_kernel_size is None else close_kernel_size
    if opening > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, odd_ellipse_kernel(opening))
    if closing > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, odd_ellipse_kernel(closing))
    if erode_kernel_size > 1:
        mask = cv2.erode(mask, odd_ellipse_kernel(erode_kernel_size))
    if dilate_kernel_size > 1:
        mask = cv2.dilate(mask, odd_ellipse_kernel(dilate_kernel_size))
    mask = filter_small_components(mask, min_area, max_component_aspect=max_component_aspect)
    if fill_holes:
        mask = fill_mask_holes(mask)
    if edge_snap_pixels > 0 or (edge_snap_left_pixels is not None and edge_snap_left_pixels > 0):
        mask = snap_mask_to_frame_edges(
            mask,
            edge_snap_pixels,
            left_pixels=edge_snap_left_pixels,
        )
    return mask


def odd_ellipse_kernel(size: int) -> np.ndarray:
    size = max(1, int(size))
    if size % 2 == 0:
        size += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def scale_optional_kernel(value: int, ratio: float) -> Optional[int]:
    if value < 0:
        return None
    return scale_kernel(value, ratio)


def scale_kernel(value: int, ratio: float) -> int:
    if value <= 0:
        return 0
    return max(1, int(round(value * ratio)))


def resize_for_processing(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return frame
    scale = float(np.clip(scale, 0.1, 1.0))
    width = max(1, int(round(frame.shape[1] * scale)))
    height = max(1, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def filter_small_components(mask: np.ndarray, min_area: int, max_component_aspect: float = 0.0) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered = np.zeros_like(mask)
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] < min_area:
            continue
        if max_component_aspect > 0:
            width = max(1, int(stats[label, cv2.CC_STAT_WIDTH]))
            height = max(1, int(stats[label, cv2.CC_STAT_HEIGHT]))
            aspect = max(width / height, height / width)
            if aspect > max_component_aspect:
                continue
        filtered[labels == label] = 255
    return filtered


def contours_from_mask(
    mask: np.ndarray,
    min_area: int,
    epsilon_ratio: float = 0.0025,
    curve_iterations: int = 0,
) -> list[np.ndarray]:
    chain_mode = cv2.CHAIN_APPROX_NONE if curve_iterations > 0 else cv2.CHAIN_APPROX_SIMPLE
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, chain_mode)
    kept: list[np.ndarray] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        epsilon = max(1.0, max(0.0, epsilon_ratio) * cv2.arcLength(contour, True))
        if epsilon_ratio > 0:
            contour = cv2.approxPolyDP(contour, epsilon, True)
        contour = smooth_closed_contour(contour, curve_iterations)
        if len(contour) >= 3:
            kept.append(contour)
    return kept


def smooth_closed_contour(contour: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0 or len(contour) < 4:
        return contour
    points = contour.reshape(-1, 2).astype(np.float32)
    for _ in range(max(0, int(iterations))):
        if len(points) < 4:
            break
        next_points = []
        for index, point in enumerate(points):
            neighbor = points[(index + 1) % len(points)]
            next_points.append(point * 0.75 + neighbor * 0.25)
            next_points.append(point * 0.25 + neighbor * 0.75)
        points = np.asarray(next_points, dtype=np.float32)
    return np.round(points).astype(np.int32).reshape(-1, 1, 2)


def edge_mask_from_contours(
    shape: tuple[int, int],
    contours: list[np.ndarray],
    thickness: int,
) -> np.ndarray:
    edge_mask = np.zeros(shape, dtype=np.uint8)
    cv2.polylines(
        edge_mask,
        contours,
        isClosed=True,
        color=255,
        thickness=max(1, thickness),
        lineType=cv2.LINE_8,
    )
    return edge_mask


def bridge_mask_gaps(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask
    kernel_size = max(3, int(pixels) * 2 + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def prepare_edge_mask(mask: np.ndarray, config: EdgeConfig) -> np.ndarray:
    edge_mask = bridge_mask_gaps(mask, config.edge_bridge_pixels)
    if config.edge_fill_holes:
        edge_mask = fill_mask_holes(edge_mask)
    if config.edge_keep_largest > 0:
        edge_mask = keep_largest_components(
            edge_mask,
            count=config.edge_keep_largest,
            min_area=config.min_area,
        )
    return edge_mask


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    if mask.size == 0:
        return mask
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    height, width = flood.shape[:2]
    flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(padded, holes)
    return filled[1:-1, 1:-1]


def snap_mask_to_frame_edges(
    mask: np.ndarray,
    pixels: int,
    left_pixels: Optional[int] = None,
) -> np.ndarray:
    base_reach = max(0, int(pixels))
    left_reach_value = base_reach if left_pixels is None else max(0, int(left_pixels))
    if mask.size == 0 or max(base_reach, left_reach_value) <= 0:
        return mask
    result = mask.copy()
    source = mask.copy()
    height, width = result.shape[:2]
    left_reach = min(left_reach_value, max(0, width - 1))
    horizontal_reach = min(base_reach, max(0, width - 1))
    vertical_reach = min(base_reach, max(0, height - 1))

    for y in range(height):
        left = np.flatnonzero(source[y, : left_reach + 1])
        if left.size:
            result[y, : int(left[0]) + 1] = 255
        right_offset = width - horizontal_reach - 1
        right = np.flatnonzero(source[y, right_offset:])
        if right.size:
            rightmost = right_offset + int(right[-1])
            result[y, rightmost:] = 255

    for x in range(width):
        top = np.flatnonzero(source[: vertical_reach + 1, x])
        if top.size:
            result[: int(top[0]) + 1, x] = 255
        bottom_offset = height - vertical_reach - 1
        bottom = np.flatnonzero(source[bottom_offset:, x])
        if bottom.size:
            bottommost = bottom_offset + int(bottom[-1])
            result[bottommost:, x] = 255
    return result


def keep_largest_components(mask: np.ndarray, count: int, min_area: int) -> np.ndarray:
    if count <= 0:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = []
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area:
            components.append((area, label))
    if not components:
        return np.zeros_like(mask)
    kept = np.zeros_like(mask)
    for _, label in sorted(components, reverse=True)[:count]:
        kept[labels == label] = 255
    return kept


def expand_mask_within(seed: np.ndarray, constraint: np.ndarray, pixels: int) -> np.ndarray:
    result = cv2.bitwise_and(seed, constraint)
    if pixels <= 0:
        return result
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    iterations = max(1, int(round(pixels / 2)))
    for _ in range(iterations):
        result = cv2.dilate(result, kernel)
        result = cv2.bitwise_and(result, constraint)
    return result


def surface_border_mask(mask: np.ndarray, margin: int) -> np.ndarray:
    kernel_size = max(3, margin * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    inner = cv2.erode(mask, kernel)
    outer = cv2.dilate(mask, kernel)
    return cv2.subtract(outer, inner)


def decode_semantic_segmentation_mask(mask_base64: str, size: tuple[int, int]) -> np.ndarray:
    raw = base64.b64decode(mask_base64)
    encoded = np.frombuffer(raw, dtype=np.uint8)
    mask = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if mask is None:
        return np.zeros((size[1], size[0]), dtype=np.uint8)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask[:, :, :3], cv2.COLOR_BGR2GRAY)
    if mask.shape[:2] != (size[1], size[0]):
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8) * 255


def blend_color(pixels: np.ndarray, color: ColorBGR, alpha: float) -> np.ndarray:
    color_arr = np.array(color, dtype=np.float32)
    return (pixels.astype(np.float32) * (1 - alpha) + color_arr * alpha).astype(np.uint8)


def blend_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    color: ColorBGR,
    alpha: float,
) -> np.ndarray:
    selected = mask > 0
    if not np.any(selected) or alpha <= 0:
        return frame
    output = frame.copy()
    color_arr = np.asarray(color, dtype=np.float32)
    pixel_alpha = (
        float(np.clip(alpha, 0.0, 1.0))
        * mask[selected].astype(np.float32)
        / 255.0
    )[:, np.newaxis]
    output[selected] = (
        output[selected].astype(np.float32) * (1.0 - pixel_alpha)
        + color_arr * pixel_alpha
    ).astype(np.uint8)
    return output


def normalize_class_filter(classes: Optional[Iterable[str]]) -> Optional[set[str]]:
    if not classes:
        return None
    normalized = {str(item).lower().strip() for item in classes if str(item).strip()}
    return normalized or None


def parse_roi(value: Optional[str]) -> Optional[Roi]:
    if value is None or not value.strip():
        return None
    parts = [float(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must have four comma-separated values: x0,y0,x1,y1")
    x0, y0, x1, y1 = parts
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("ROI values must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return x0, y0, x1, y1


def parse_polygons(value: Optional[str]) -> Optional[tuple[Polygon, ...]]:
    if value is None or not value.strip():
        return None
    polygons: list[Polygon] = []
    for raw_polygon in value.split(";"):
        points: list[Point] = []
        for raw_point in raw_polygon.strip().split():
            parts = [float(part.strip()) for part in raw_point.split(",")]
            if len(parts) != 2:
                raise ValueError("Polygon points must be x,y pairs separated by spaces")
            x, y = parts
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Polygon coordinates must be normalized values from 0 to 1")
            points.append((x, y))
        if len(points) < 3:
            raise ValueError("Each polygon must contain at least three points")
        polygons.append(tuple(points))
    return tuple(polygons) or None


def surface_preset_polygons(name: Optional[str]) -> Optional[tuple[Polygon, ...]]:
    if name is None or name.strip().lower() in {"", "none"}:
        return None
    normalized = name.strip().lower()
    if normalized not in {
        "yeongildae",
        "yeongildae-road",
        "yeongildae-road-strict",
        "hakpa-harbor-road",
    }:
        raise ValueError(
            "surface preset must be 'none', 'yeongildae', 'yeongildae-road', "
            "'yeongildae-road-strict', or 'hakpa-harbor-road'"
        )
    if normalized == "hakpa-harbor-road":
        return (
            (
                (0.20, 0.23),
                (0.43, 0.20),
                (0.58, 0.29),
                (0.73, 0.43),
                (0.92, 0.61),
                (1.00, 0.72),
                (1.00, 1.00),
                (0.12, 1.00),
                (0.18, 0.65),
                (0.20, 0.43),
            ),
        )
    if normalized == "yeongildae-road-strict":
        return (
            (
                (0.00, 0.62),
                (0.10, 0.60),
                (0.20, 0.58),
                (0.33, 0.56),
                (0.46, 0.52),
                (0.55, 0.44),
                (0.61, 0.34),
                (0.67, 0.27),
                (0.78, 0.22),
                (1.00, 0.18),
                (1.00, 1.00),
                (0.00, 1.00),
            ),
        )
    if normalized == "yeongildae-road":
        return (
            (
                (0.00, 0.49),
                (0.11, 0.49),
                (0.19, 0.45),
                (0.31, 0.44),
                (0.42, 0.44),
                (0.50, 0.43),
                (0.56, 0.39),
                (0.60, 0.31),
                (0.66, 0.24),
                (0.77, 0.20),
                (1.00, 0.16),
                (1.00, 1.00),
                (0.00, 1.00),
            ),
        )
    return (
        (
            (0.00, 0.40),
            (0.14, 0.40),
            (0.24, 0.36),
            (0.39, 0.36),
            (0.47, 0.39),
            (0.55, 0.38),
            (0.60, 0.31),
            (0.66, 0.24),
            (0.77, 0.20),
            (1.00, 0.16),
            (1.00, 1.00),
            (0.00, 1.00),
        ),
    )


def parse_bgr(value: str) -> ColorBGR:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 3:
        raise ValueError("Color must have three comma-separated BGR integers")
    return tuple(int(np.clip(part, 0, 255)) for part in parts)  # type: ignore[return-value]
