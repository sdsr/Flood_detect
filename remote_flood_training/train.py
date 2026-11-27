from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune the existing single-class YOLO26s segmentation checkpoint."
    )
    parser.add_argument("--data", default=str(ROOT / "prepared" / "flood_water_v1" / "data.yaml"))
    parser.add_argument("--model", default=str(ROOT / "models" / "flood_yolo26s_current_best.pt"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=-1, help="-1 lets Ultralytics choose a safe batch size.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--name", default="merged_stage1")
    parser.add_argument("--project", default=str(ROOT / "runs" / "flood_yolo26s"))
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr0", type=float, default=0.0005)
    parser.add_argument("--resume", metavar="LAST_PT", help="Only for resuming this exact interrupted run.")
    parser.add_argument("--check-only", action="store_true", help="Load inputs and exit before training.")
    parser.add_argument(
        "--skip-validation-check",
        action="store_true",
        help="Expert-only override; allow training without a matching validation report.",
    )
    return parser


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def dataset_fingerprint(dataset: Path) -> str:
    digest = hashlib.sha256()
    data_yaml = dataset / "data.yaml"
    digest.update(data_yaml.read_bytes())
    samples: list[tuple[Path, Path]] = []
    for split in ("train", "val", "test"):
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            continue
        for image_path in image_dir.iterdir():
            if not image_path.is_file():
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.is_file():
                samples.append((image_path, label_path))
    for image_path, label_path in sorted(
        samples, key=lambda item: item[0].relative_to(dataset).as_posix()
    ):
        digest.update(image_path.relative_to(dataset).as_posix().encode("utf-8"))
        digest.update(str(image_path.stat().st_size).encode("ascii"))
        digest.update(label_path.relative_to(dataset).as_posix().encode("utf-8"))
        digest.update(label_path.read_bytes())
    return digest.hexdigest().upper()


def require_validated_dataset(data_path: Path) -> None:
    dataset = data_path.parent
    report_path = dataset / "validation_report.json"
    if not report_path.is_file():
        raise SystemExit(
            f"validation report not found: {report_path}\n"
            "Run validate_dataset.py after preparing the dataset."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("ok") is not True:
        raise SystemExit(f"dataset validation failed; inspect: {report_path}")
    expected = str(report.get("dataset_fingerprint", ""))
    actual = dataset_fingerprint(dataset)
    if not expected or expected != actual:
        raise SystemExit(
            "dataset changed after validation. Run validate_dataset.py again before training.\n"
            f"expected fingerprint: {expected or '<missing>'}\nactual fingerprint:   {actual}"
        )
    print(f"validated dataset fingerprint: {actual}")


def main() -> int:
    args = build_parser().parse_args()
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install requirements and a CUDA-enabled PyTorch build first.") from exc

    if args.resume:
        if not torch.cuda.is_available() and str(args.device).lower() not in {"cpu", "mps"}:
            raise SystemExit(
                "CUDA is not available. Do not run the long training on CPU; install the matching CUDA PyTorch build."
            )
        checkpoint = Path(args.resume).resolve()
        if not checkpoint.is_file():
            raise SystemExit(f"resume checkpoint not found: {checkpoint}")
        print(f"resuming exact interrupted run: {checkpoint}")
        model = YOLO(str(checkpoint))
        model.train(resume=True)
        return 0

    data_path = Path(args.data).resolve()
    if not data_path.is_file():
        raise SystemExit(f"dataset yaml not found: {data_path}")
    if not args.skip_validation_check:
        require_validated_dataset(data_path)

    checkpoint = Path(args.model).resolve()
    if not checkpoint.is_file():
        raise SystemExit(
            f"base checkpoint not found: {checkpoint}\n"
            "Copy the current YOLO26s best.pt to models/flood_yolo26s_current_best.pt."
        )

    print(f"warm-start checkpoint: {checkpoint}")
    print(f"checkpoint sha256: {sha256(checkpoint)}")
    print("mode: new fine-tuning run (resume=False)")
    model = YOLO(str(checkpoint))
    if getattr(model, "task", None) != "segment":
        raise SystemExit(f"checkpoint task must be 'segment', got: {getattr(model, 'task', None)!r}")
    print(f"checkpoint task: {model.task}")
    print(f"checkpoint classes: {getattr(model, 'names', None)}")
    if args.check_only:
        print("input check passed; training was not started")
        return 0
    if not torch.cuda.is_available() and str(args.device).lower() not in {"cpu", "mps"}:
        raise SystemExit(
            "CUDA is not available. Do not run the long training on CPU; install the matching CUDA PyTorch build."
        )

    model.train(
        data=str(data_path),
        task="segment",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(Path(args.project).resolve()),
        name=args.name,
        patience=args.patience,
        optimizer="AdamW",
        lr0=args.lr0,
        weight_decay=0.0005,
        mask_ratio=2,
        mosaic=0.20,
        close_mosaic=20,
        copy_paste=0.0,
        mixup=0.0,
        hsv_h=0.01,
        hsv_s=0.35,
        hsv_v=0.25,
        degrees=0.0,
        translate=0.05,
        scale=0.20,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        seed=20260804,
        deterministic=True,
        plots=True,
        val=True,
    )

    trainer = getattr(model, "trainer", None)
    best_value = getattr(trainer, "best", None) if trainer else None
    best = Path(str(best_value)) if best_value else Path(args.project) / args.name / "weights" / "best.pt"
    print(f"best model: {best.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
