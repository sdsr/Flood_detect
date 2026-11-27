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

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_PLT = True
except Exception:
    HAS_PLT = False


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
    ap = argparse.ArgumentParser(description="Exp01: confidence vs precision/recall trade-off on val (pixel-level).")
    ap.add_argument("--model", default="models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt")
    ap.add_argument("--confs", default="0.1,0.15,0.25,0.35,0.45,0.55,0.65")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--outdir", default="outputs/experiments/01_conf_pr")
    args = ap.parse_args()

    confs = [float(c) for c in args.confs.split(",") if c.strip()]
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    det = YOLO(str(ROOT / args.model))
    images = sorted((VAL / "images").glob("*.jpg"))
    lbl_dir = VAL / "labels"

    gts = {}
    bgr = {}
    for ip in images:
        im = cv2.imread(str(ip))
        if im is None:
            continue
        bgr[ip.stem] = im
        h, w = im.shape[:2]
        gts[ip.stem] = polys_to_mask(lbl_dir / f"{ip.stem}.txt", h, w, "1")

    rows = []
    for conf in confs:
        ious, recs, precs = [], [], []
        miss = 0
        gtpos = 0
        for stem, im in bgr.items():
            h, w = im.shape[:2]
            r = det.predict(im, conf=conf, imgsz=args.imgsz, classes=[1], verbose=False)[0]
            pred = yolo_polys_to_mask(list(r.masks.xy) if r.masks is not None else [], h, w)
            iou, rec, prec = stats(gts[stem], pred)
            ious.append(iou)
            if gts[stem].sum() > 0:
                gtpos += 1
                recs.append(rec)
                if pred.sum() == 0:
                    miss += 1
            if pred.sum() > 0:
                precs.append(prec)
        mi, mr, mp = nanmean(ious), nanmean(recs), nanmean(precs)
        f1 = (2 * mr * mp / (mr + mp)) if (mr + mp) > 0 else 0.0
        rows.append((conf, mi, mr, mp, f1, miss, gtpos))
        print(f"conf={conf:.2f}  mIoU={mi:.3f}  recall={mr:.3f}  prec={mp:.3f}  F1={f1:.3f}  miss={miss}/{gtpos}", flush=True)

    # text report
    report = outdir / "conf_pr_report.txt"
    with report.open("w", encoding="utf-8") as f:
        f.write(f"{'conf':>6} {'mIoU':>7} {'recall':>7} {'prec':>7} {'F1':>7} {'miss':>7}\n")
        for conf, mi, mr, mp, f1, miss, gtpos in rows:
            f.write(f"{conf:>6.2f} {mi:>7.3f} {mr:>7.3f} {mp:>7.3f} {f1:>7.3f} {miss:>3}/{gtpos}\n")
    best = max(rows, key=lambda r: r[4])
    print(f"best F1: conf={best[0]:.2f} (F1={best[4]:.3f}, recall={best[2]:.3f}, prec={best[3]:.3f})", flush=True)

    if HAS_PLT:
        rec = [r[2] for r in rows]
        prec = [r[3] for r in rows]
        f1s = [r[4] for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].plot(rec, prec, "o-", color="#1f77b4")
        for conf, _, mr, mp, *_ in rows:
            axes[0].annotate(f"{conf}", (mr, mp), textcoords="offset points", xytext=(5, 5), fontsize=9)
        axes[0].set_xlabel("recall")
        axes[0].set_ylabel("precision")
        axes[0].set_title("Precision-Recall trade-off (val, muddy)")
        axes[0].set_xlim(0, 1)
        axes[0].set_ylim(0, 1)
        axes[0].grid(True, alpha=0.3)
        axes[1].plot([r[0] for r in rows], rec, "o-", label="recall", color="#2ca02c")
        axes[1].plot([r[0] for r in rows], prec, "o-", label="precision", color="#d62728")
        axes[1].plot([r[0] for r in rows], f1s, "o-", label="F1", color="#9467bd")
        axes[1].set_xlabel("confidence threshold")
        axes[1].set_ylabel("score")
        axes[1].set_title("Metrics vs confidence")
        axes[1].set_ylim(0, 1)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(str(outdir / "conf_pr_curve.png"), dpi=120)
        print(f"saved plot: {outdir / 'conf_pr_curve.png'}", flush=True)

    print(f"saved report: {report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
