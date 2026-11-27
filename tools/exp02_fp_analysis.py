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

TP_COLOR = (90, 220, 90)   # green: correct
FP_COLOR = (60, 60, 235)    # red: over-detection
FN_COLOR = (235, 170, 40)   # blue-ish: missed


def polys_to_mask(label_path: Path, h: int, w: int, cls: str = "1") -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    if not label_path.exists():
        return m
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 7 or p[0] != cls:
            continue
        c = [float(v) for v in p[1:]]
        pts = np.array([[int(c[i] * w), int(c[i + 1] * h)] for i in range(0, len(c) - 1, 2)], np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m


def yolo_polys_to_mask(polys, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for poly in polys:
        pts = np.asarray(poly, np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m


def tpfpfn_overlay(im, gt, pred, alpha=0.5):
    gt_b = gt.astype(bool)
    pr_b = pred.astype(bool)
    tp = gt_b & pr_b
    fp = pr_b & ~gt_b
    fn = gt_b & ~pr_b
    out = im.copy()
    layer = im.copy()
    layer[tp] = TP_COLOR
    layer[fp] = FP_COLOR
    layer[fn] = FN_COLOR
    mask_any = tp | fp | fn
    out[mask_any] = cv2.addWeighted(layer, alpha, im, 1 - alpha, 0)[mask_any]
    fp_ratio = fp.sum() / max(1, pr_b.sum())
    return out, int(tp.sum()), int(fp.sum()), int(fn.sum()), fp_ratio


def label_bar(image, text, color=(255, 255, 255)):
    barred = cv2.copyMakeBorder(image, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:50], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return barred


def resize_w(image, width):
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def main() -> int:
    ap = argparse.ArgumentParser(description="Exp02: visualize TP/FP/FN at two confidences.")
    ap.add_argument("--model", default="models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt")
    ap.add_argument("--conf-a", type=float, default=0.25)
    ap.add_argument("--conf-b", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--panel-width", type=int, default=360)
    ap.add_argument("--outdir", default="outputs/experiments/02_fp_analysis")
    args = ap.parse_args()

    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    det = YOLO(str(ROOT / args.model))
    images = sorted((VAL / "images").glob("*.jpg"))
    lbl_dir = VAL / "labels"

    rows = []
    for ip in images:
        im = cv2.imread(str(ip))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt = polys_to_mask(lbl_dir / f"{ip.stem}.txt", h, w, "1")
        if gt.sum() == 0:
            continue  # only frames with GT

        ra = det.predict(im, conf=args.conf_a, imgsz=args.imgsz, classes=[1], verbose=False)[0]
        rb = det.predict(im, conf=args.conf_b, imgsz=args.imgsz, classes=[1], verbose=False)[0]
        pa = yolo_polys_to_mask(list(ra.masks.xy) if ra.masks is not None else [], h, w)
        pb = yolo_polys_to_mask(list(rb.masks.xy) if rb.masks is not None else [], h, w)

        oa, tpa, fpa, fna, fra = tpfpfn_overlay(im, gt, pa)
        ob, tpb, fpb, fnb, frb = tpfpfn_overlay(im, gt, pb)

        panels = [
            label_bar(resize_w(im, args.panel_width), f"{ip.stem[-9:]} INPUT"),
            label_bar(resize_w(oa, args.panel_width), f"conf{args.conf_a} FP{fpa} FN{fna} fp%{fra*100:.0f}", FP_COLOR),
            label_bar(resize_w(ob, args.panel_width), f"conf{args.conf_b} FP{fpb} FN{fnb} fp%{frb*100:.0f}", FP_COLOR),
        ]
        h0 = panels[0].shape[0]
        sep = np.full((h0, 4, 3), 60, np.uint8)
        row = panels[0]
        for pp in panels[1:]:
            row = cv2.hconcat([row, sep, pp])
        rows.append(row)
        print(f"{ip.stem[-9:]}: conf{args.conf_a} FP={fpa} -> conf{args.conf_b} FP={fpb}", flush=True)

    if not rows:
        raise SystemExit("no GT frames")
    out_path = outdir / "fp_analysis.jpg"
    cv2.imwrite(str(out_path), cv2.vconcat(rows))
    print("legend: green=TP(correct)  red=FP(over-detect)  blue=FN(missed)", flush=True)
    print(f"saved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
