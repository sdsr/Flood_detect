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


def filter_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return mask
    num, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 1
    return out


def stats(gt: np.ndarray, pred: np.ndarray):
    gt_b = gt.astype(bool)
    pr_b = pred.astype(bool)
    inter = int(np.logical_and(gt_b, pr_b).sum())
    g = int(gt_b.sum())
    p = int(pr_b.sum())
    union = g + p - inter
    iou = inter / union if union else (1.0 if g == 0 and p == 0 else 0.0)
    rec = inter / g if g else float("nan")
    prec = inter / p if p else float("nan")
    return iou, rec, prec


def nanmean(vals):
    arr = np.array([v for v in vals if not np.isnan(v)], dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description="Exp03: small-mask removal post-processing effect (conf fixed).")
    ap.add_argument("--model", default="models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--min-areas", default="0,300,800,1500,3000,5000")
    ap.add_argument("--outdir", default="outputs/experiments/03_postproc")
    args = ap.parse_args()

    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    min_areas = [int(x) for x in args.min_areas.split(",") if x.strip()]

    from ultralytics import YOLO

    det = YOLO(str(ROOT / args.model))
    images = sorted((VAL / "images").glob("*.jpg"))
    lbl_dir = VAL / "labels"

    cache = {}
    for ip in images:
        im = cv2.imread(str(ip))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt = polys_to_mask(lbl_dir / f"{ip.stem}.txt", h, w, "1")
        r = det.predict(im, conf=args.conf, imgsz=args.imgsz, classes=[1], verbose=False)[0]
        pred = yolo_polys_to_mask(list(r.masks.xy) if r.masks is not None else [], h, w)
        cache[ip.stem] = (gt, pred)

    rows = []
    for ma in min_areas:
        ious, recs, precs = [], [], []
        miss = 0
        gtpos = 0
        for stem, (gt, pred) in cache.items():
            pf = filter_small(pred, ma)
            iou, rec, prec = stats(gt, pf)
            ious.append(iou)
            if gt.sum() > 0:
                gtpos += 1
                recs.append(rec)
                if pf.sum() == 0:
                    miss += 1
            if pf.sum() > 0:
                precs.append(prec)
        mi, mr, mp = nanmean(ious), nanmean(recs), nanmean(precs)
        f1 = (2 * mr * mp / (mr + mp)) if (mr + mp) > 0 else 0.0
        rows.append((ma, mi, mr, mp, f1, miss, gtpos))
        print(f"min_area={ma:>5}  mIoU={mi:.3f}  recall={mr:.3f}  prec={mp:.3f}  F1={f1:.3f}  miss={miss}/{gtpos}", flush=True)

    report = outdir / "postproc_report.txt"
    with report.open("w", encoding="utf-8") as f:
        f.write(f"conf={args.conf}\n")
        f.write(f"{'min_area':>9} {'mIoU':>7} {'recall':>7} {'prec':>7} {'F1':>7} {'miss':>7}\n")
        for ma, mi, mr, mp, f1, miss, gtpos in rows:
            f.write(f"{ma:>9} {mi:>7.3f} {mr:>7.3f} {mp:>7.3f} {f1:>7.3f} {miss:>3}/{gtpos}\n")
    best = max(rows, key=lambda r: r[4])
    print(f"best F1: min_area={best[0]} (F1={best[4]:.3f}, recall={best[2]:.3f}, prec={best[3]:.3f})", flush=True)
    print(f"saved report: {report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
