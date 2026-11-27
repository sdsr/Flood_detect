from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


METRIC_FIELDS = (
    "model",
    "box_mAP50",
    "box_mAP50_95",
    "mask_mAP50",
    "mask_mAP50_95",
    "focus_class",
    "focus_box_P",
    "focus_box_R",
    "focus_box_mAP50",
    "focus_mask_P",
    "focus_mask_R",
    "focus_mask_mAP50",
    "focus_mask_mAP50_95",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one or more YOLO segmentation checkpoints on a labeled dataset "
            "and report overall and per-class metrics, focused on muddy_water. "
            "Use this to compare models with real numbers instead of eyeballing frames."
        )
    )
    parser.add_argument("--data", required=True, help="Dataset data.yaml that defines a val split.")
    parser.add_argument(
        "--models",
        required=True,
        nargs="+",
        help="One or more YOLO segmentation .pt paths to evaluate and compare.",
    )
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Confidence threshold. Keep low for mAP-style evaluation.",
    )
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold used during evaluation.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="val", choices=("val", "test", "train"))
    parser.add_argument("--project", default="runs/segment/eval")
    parser.add_argument(
        "--focus-class",
        default="muddy_water",
        help="Class name to highlight in the comparison table.",
    )
    parser.add_argument("--output", default=None, help="Optional CSV path for the comparison table.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"data yaml not found: {data_path}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed. Run: "
            ".\\.venv\\Scripts\\python.exe -m pip install -r .\\requirements-yolo.txt"
        ) from exc

    rows: list[dict] = []
    for model_path in args.models:
        path = Path(model_path)
        if not path.exists():
            print(f"WARNING: skip missing model: {path}", file=sys.stderr)
            continue

        model = YOLO(str(path))
        check_class_scheme(model, data_path, args.focus_class)
        metrics = model.val(
            data=str(data_path),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            split=args.split,
            project=args.project,
            name=path.stem,
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        row = summarize(metrics, model_name=path.stem, focus_class=args.focus_class)
        rows.append(row)
        print_row(row)

    if not rows:
        raise SystemExit("no models were evaluated")

    print_table(rows, focus_class=args.focus_class)
    if args.output:
        write_csv(Path(args.output), rows)
        print(f"saved comparison CSV: {Path(args.output).resolve()}")
    return 0


def check_class_scheme(model, data_path: Path, focus_class: str) -> None:
    # Evaluating a model whose class names differ from the dataset gives
    # misleading numbers, so warn loudly instead of failing silently.
    model_names = set(str(v).lower() for v in (getattr(model, "names", {}) or {}).values())
    data_names = set(read_yaml_class_names(data_path))
    if focus_class.lower() not in model_names:
        print(
            f"WARNING: model classes {sorted(model_names)} do not contain "
            f"focus class '{focus_class}'. Per-class numbers may be empty.",
            file=sys.stderr,
        )
    if data_names and model_names and data_names != model_names:
        print(
            f"WARNING: model classes {sorted(model_names)} differ from dataset "
            f"classes {sorted(data_names)}. Compare only models that share the "
            "dataset class scheme.",
            file=sys.stderr,
        )


def read_yaml_class_names(data_path: Path) -> list[str]:
    names: list[str] = []
    in_names = False
    for raw in data_path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.strip().startswith("names:"):
            in_names = True
            continue
        if in_names:
            stripped = line.strip()
            if not stripped or not (line.startswith(" ") or line.startswith("\t")):
                break
            if ":" in stripped:
                names.append(stripped.split(":", 1)[1].strip().lower())
    return names


def summarize(metrics, model_name: str, focus_class: str) -> dict:
    names = getattr(metrics, "names", {}) or {}
    results = getattr(metrics, "results_dict", {}) or {}
    row = {
        "model": model_name,
        "box_mAP50": results.get("metrics/mAP50(B)"),
        "box_mAP50_95": results.get("metrics/mAP50-95(B)"),
        "mask_mAP50": results.get("metrics/mAP50(M)"),
        "mask_mAP50_95": results.get("metrics/mAP50-95(M)"),
        "focus_class": focus_class,
        "focus_box_P": None,
        "focus_box_R": None,
        "focus_box_mAP50": None,
        "focus_mask_P": None,
        "focus_mask_R": None,
        "focus_mask_mAP50": None,
        "focus_mask_mAP50_95": None,
    }
    target_idx = class_index_for_name(names, focus_class)
    if target_idx is None:
        return row

    box_stats = per_class_result(getattr(metrics, "box", None), target_idx)
    if box_stats is not None:
        precision, recall, ap50, _ = box_stats
        row["focus_box_P"] = precision
        row["focus_box_R"] = recall
        row["focus_box_mAP50"] = ap50

    mask_stats = per_class_result(getattr(metrics, "seg", None), target_idx)
    if mask_stats is not None:
        precision, recall, ap50, ap = mask_stats
        row["focus_mask_P"] = precision
        row["focus_mask_R"] = recall
        row["focus_mask_mAP50"] = ap50
        row["focus_mask_mAP50_95"] = ap
    return row


def class_index_for_name(names: dict, focus_class: str) -> int | None:
    target = focus_class.lower().strip()
    for idx, name in names.items():
        if str(name).lower().strip() == target:
            return int(idx)
    return None


def per_class_result(metric, target_idx: int):
    if metric is None:
        return None
    ap_class_index = list(getattr(metric, "ap_class_index", []) or [])
    if target_idx not in ap_class_index:
        return None
    position = ap_class_index.index(target_idx)
    try:
        precision, recall, ap50, ap = metric.class_result(position)
        return float(precision), float(recall), float(ap50), float(ap)
    except (IndexError, TypeError, ValueError):
        return None


def fmt(value) -> str:
    if value is None:
        return "  n/a"
    return f"{value:.3f}"


def print_row(row: dict) -> None:
    print(
        f"[{row['model']}] "
        f"mask_mAP50={fmt(row['mask_mAP50'])} "
        f"{row['focus_class']}: maskP={fmt(row['focus_mask_P'])} "
        f"maskR={fmt(row['focus_mask_R'])} maskAP50={fmt(row['focus_mask_mAP50'])}"
    )


def print_table(rows: list[dict], focus_class: str) -> None:
    print("\n=== model comparison (sorted by focus mask mAP50) ===")
    header = (
        f"{'model':44} {'mask_mAP50':>10} {'mask_mAP50-95':>13} "
        f"{focus_class + '_P':>16} {focus_class + '_R':>16} {focus_class + '_AP50':>16}"
    )
    print(header)
    print("-" * len(header))

    def sort_key(item: dict):
        value = item.get("focus_mask_mAP50")
        return value if value is not None else -1.0

    for row in sorted(rows, key=sort_key, reverse=True):
        print(
            f"{row['model'][:44]:44} {fmt(row['mask_mAP50']):>10} "
            f"{fmt(row['mask_mAP50_95']):>13} {fmt(row['focus_mask_P']):>16} "
            f"{fmt(row['focus_mask_R']):>16} {fmt(row['focus_mask_mAP50']):>16}"
        )


def write_csv(output_path: Path, rows: list[dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in METRIC_FIELDS})


if __name__ == "__main__":
    raise SystemExit(main())
