from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a YOLO segmentation model for water edges.")
    parser.add_argument("--data", default="datasets/water_seg/data.yaml")
    parser.add_argument("--model", default="yolo11n-seg.pt", help="Pretrained YOLO segmentation checkpoint")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="runs/water_seg")
    parser.add_argument("--name", default="yolo11n_water")
    parser.add_argument("--patience", type=int, default=100, help="Early-stopping patience in epochs.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--exist-ok", action="store_true", help="Allow reusing an existing run directory.")
    parser.add_argument("--single-cls", action="store_true", help="Train all classes as one class.")
    parser.add_argument("--mask-ratio", type=int, default=4, help="Segmentation mask downsample ratio. Lower is finer but heavier.")
    parser.add_argument("--no-overlap-mask", action="store_true", help="Disable overlap-mask training behavior.")
    parser.add_argument("--cls", type=float, default=0.5, help="Classification loss gain.")
    parser.add_argument("--cls-pw", type=float, default=0.0, help="Class imbalance power weight, 0 disables.")
    parser.add_argument("--box", type=float, default=7.5, help="Box loss gain.")
    parser.add_argument("--dfl", type=float, default=1.5, help="DFL loss gain.")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision.")

    # Augmentation knobs. Defaults match Ultralytics so existing commands keep
    # the same behavior; override only when you want stronger augmentation.
    augment = parser.add_argument_group("augmentation")
    augment.add_argument("--hsv-h", type=float, default=0.015, help="Hue jitter fraction.")
    augment.add_argument("--hsv-s", type=float, default=0.7, help="Saturation jitter fraction.")
    augment.add_argument("--hsv-v", type=float, default=0.4, help="Value/brightness jitter fraction.")
    augment.add_argument("--degrees", type=float, default=0.0, help="Rotation degrees.")
    augment.add_argument("--translate", type=float, default=0.1, help="Translation fraction.")
    augment.add_argument("--scale", type=float, default=0.5, help="Scale gain.")
    augment.add_argument("--shear", type=float, default=0.0, help="Shear degrees.")
    augment.add_argument("--perspective", type=float, default=0.0, help="Perspective fraction.")
    augment.add_argument("--flipud", type=float, default=0.0, help="Vertical flip probability.")
    augment.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability.")
    augment.add_argument("--mosaic", type=float, default=1.0, help="Mosaic probability.")
    augment.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic for the final N epochs.")
    augment.add_argument("--mixup", type=float, default=0.0, help="MixUp probability.")
    augment.add_argument("--copy-paste", type=float, default=0.0, help="Copy-paste probability (segmentation).")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"dataset yaml not found: {data_path}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed. Run: "
            ".\\.venv\\Scripts\\python.exe -m pip install -r .\\requirements-yolo.txt"
        ) from exc

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        task="segment",
        patience=args.patience,
        workers=args.workers,
        optimizer=args.optimizer,
        exist_ok=args.exist_ok,
        single_cls=args.single_cls,
        mask_ratio=args.mask_ratio,
        overlap_mask=not args.no_overlap_mask,
        cls=args.cls,
        cls_pw=args.cls_pw,
        box=args.box,
        dfl=args.dfl,
        lr0=args.lr0,
        weight_decay=args.weight_decay,
        amp=not args.no_amp,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        perspective=args.perspective,
        flipud=args.flipud,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
    )
    best = Path(getattr(model.trainer, "best", "")) if getattr(model, "trainer", None) is not None else Path()
    if not best:
        best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"best model: {best.resolve()}")
    print("copy it to a model path under: models/flood_seg/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
