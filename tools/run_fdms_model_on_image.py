from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the FDMS YOLO flood-segmentation overlay on one image."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fdms-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = Path(args.source)
    model = Path(args.model)
    fdms_root = Path(args.fdms_root)
    output_dir = Path(args.output_dir)

    for path, label in ((source, "image"), (model, "model"), (fdms_root, "FDMS root")):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    sys.path.insert(0, str(fdms_root))
    from detector.flood_seg_overlay import (  # noqa: PLC0415
        FloodSegModel,
        FloodSegOverlayOptions,
        blend_overlay,
        prepare_flood_mask,
    )

    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot decode image: {source}")

    predictor = FloodSegModel(
        str(model),
        device=args.device,
        imgsz=args.imgsz,
        confidence=args.conf,
        half=args.device.lower() != "cpu",
    )
    raw_mask, max_confidence = predictor.predict_mask(image)
    options = FloodSegOverlayOptions(
        inference_fps=5.0,
        mask_alpha=0.40,
        color=(255, 255, 0),
        min_area=4800,
        close_kernel=21,
        fill_holes=True,
        edge_snap_pixels=32,
        edge_snap_left_pixels=64,
        use_channel_roi=False,
    )
    final_mask = prepare_flood_mask(raw_mask, image.shape[:2], options)
    overlay = blend_overlay(
        image,
        final_mask,
        color=options.color,
        alpha=options.mask_alpha,
    )

    comparison = np.concatenate((image, overlay), axis=1)
    cv2.putText(
        comparison,
        "Original",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        comparison,
        f"YOLO26s flood overlay  conf={max_confidence:.3f}",
        (image.shape[1] + 20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = source.stem
    overlay_path = output_dir / f"{stem}_yolo26s_overlay.jpg"
    comparison_path = output_dir / f"{stem}_yolo26s_comparison.jpg"
    mask_path = output_dir / f"{stem}_yolo26s_mask.png"
    cv2.imwrite(str(overlay_path), overlay)
    cv2.imwrite(str(comparison_path), comparison)
    cv2.imwrite(str(mask_path), final_mask)

    pixels = int(np.count_nonzero(final_mask))
    metrics = {
        "source": str(source),
        "model": str(model),
        "resolution": [int(image.shape[1]), int(image.shape[0])],
        "max_confidence": round(float(max_confidence), 6),
        "mask_pixels": pixels,
        "mask_area_fraction": round(pixels / float(final_mask.size), 6),
        "overlay": str(overlay_path.resolve()),
        "comparison": str(comparison_path.resolve()),
        "mask": str(mask_path.resolve()),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
