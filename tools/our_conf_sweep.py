from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VAL = ROOT / "datasets" / "yeongildae_manual_5s_labeled30_bg30" / "val"
FRAMES = [
    "yeongildae_00024_00121000ms",
    "yeongildae_00064_00321000ms",
    "yeongildae_00176_00881000ms",
]
GT_COLOR = (80, 230, 80)
PRED_COLOR = (0, 170, 255)


def draw_gt(image, label_path: Path) -> int:
    if not label_path.exists():
        return 0
    h, w = image.shape[:2]
    polys = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        p = raw.split()
        if len(p) < 7 or p[0] != "1":
            continue
        c = [float(v) for v in p[1:]]
        pts = np.array([[int(c[i] * w), int(c[i + 1] * h)] for i in range(0, len(c) - 1, 2)], np.int32)
        if len(pts) >= 3:
            polys.append(pts)
    if polys:
        ov = image.copy()
        for pts in polys:
            cv2.fillPoly(ov, [pts], GT_COLOR)
        cv2.addWeighted(ov, 0.35, image, 0.65, 0, image)
        for pts in polys:
            cv2.polylines(image, [pts], True, GT_COLOR, 2, cv2.LINE_AA)
    return len(polys)


def draw_polys(image, polygons, color, alpha=0.4, thickness=2) -> int:
    valid = [np.asarray(p, dtype=np.int32) for p in polygons if len(np.asarray(p)) >= 3]
    if not valid:
        return 0
    overlay = image.copy()
    for pts in valid:
        cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    for pts in valid:
        cv2.polylines(image, [pts], True, color, thickness, cv2.LINE_AA)
    return len(valid)


def label_bar(image, text, color=(255, 255, 255)):
    barred = cv2.copyMakeBorder(image, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:48], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    return barred


def resize_w(image, width):
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sweep our yolo11n confidence threshold on representative frames.")
    ap.add_argument("--model", default="models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt")
    ap.add_argument("--confs", default="0.25,0.15,0.1,0.05")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--class-id", type=int, default=1)
    ap.add_argument("--panel-width", type=int, default=340)
    ap.add_argument("--out", default="outputs/zeroshot/our_conf_sweep.jpg")
    args = ap.parse_args()

    confs = [float(c) for c in args.confs.split(",") if c.strip()]

    from ultralytics import YOLO

    det = YOLO(str(ROOT / args.model))
    rows = []
    for stem in FRAMES:
        im = cv2.imread(str(VAL / "images" / f"{stem}.jpg"))
        if im is None:
            print(f"skip {stem}", file=sys.stderr)
            continue
        gt_panel = im.copy()
        ngt = draw_gt(gt_panel, VAL / "labels" / f"{stem}.txt")
        panels = [label_bar(resize_w(gt_panel, args.panel_width), f"{stem[-9:]} GT x{ngt}", GT_COLOR)]
        line = [stem[-9:]]
        for conf in confs:
            r = det.predict(im, conf=conf, imgsz=args.imgsz, classes=[args.class_id], verbose=False)[0]
            polys = list(r.masks.xy) if r.masks is not None else []
            confs_arr = r.boxes.conf.cpu().numpy() if (r.boxes is not None and len(r.boxes)) else np.array([])
            top = float(confs_arr.max()) if confs_arr.size else 0.0
            p = im.copy()
            n = draw_polys(p, polys, PRED_COLOR)
            panels.append(label_bar(resize_w(p, args.panel_width), f"conf{conf} x{n} top{top:.2f}", PRED_COLOR))
            line.append(f"conf{conf}:{n}")
        h0 = panels[0].shape[0]
        sep = np.full((h0, 4, 3), 60, np.uint8)
        row = panels[0]
        for pp in panels[1:]:
            row = cv2.hconcat([row, sep, pp])
        rows.append(row)
        print(" ".join(line), flush=True)

    if not rows:
        raise SystemExit("no frames")
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.vconcat(rows))
    print(f"saved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
