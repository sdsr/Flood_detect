from __future__ import annotations

import argparse
import sys
import time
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
    return iou, rec, prec, g, p


def nanmean(vals):
    arr = np.array([v for v in vals if not np.isnan(v)], dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description="Quantitative eval of our / SAM3 / combined masks vs muddy GT.")
    ap.add_argument("--our-model", default="models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt")
    ap.add_argument("--our-conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--sam3-model", default="facebook/sam3")
    ap.add_argument("--sam3-text", default="muddy water")
    ap.add_argument("--sam3-threshold", type=float, default=0.2)
    args = ap.parse_args()

    img_dir = VAL / "images"
    lbl_dir = VAL / "labels"
    images = sorted(img_dir.glob("*.jpg"))
    print(f"val images: {len(images)}", flush=True)

    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    from ultralytics import YOLO

    det = YOLO(str(ROOT / args.our_model))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading SAM3 on {dev} ...", flush=True)
    sm = Sam3Model.from_pretrained(args.sam3_model).to(dev)
    sm.eval()
    sp = Sam3Processor.from_pretrained(args.sam3_model)

    agg = {k: {"iou": [], "rec": [], "prec": []} for k in ("our", "sam3", "comb")}
    gt_pos = 0
    miss = {"our": 0, "sam3": 0, "comb": 0}

    for idx, ip in enumerate(images):
        im = cv2.imread(str(ip))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt = polys_to_mask(lbl_dir / f"{ip.stem}.txt", h, w, "1")
        has_gt = gt.sum() > 0

        r = det.predict(im, conf=args.our_conf, imgsz=args.imgsz, classes=[1], verbose=False)[0]
        our = yolo_polys_to_mask(list(r.masks.xy) if r.masks is not None else [], h, w)

        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        inp = sp(images=pil, text=args.sam3_text, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = sm(**inp)
        res = sp.post_process_instance_segmentation(
            out, threshold=args.sam3_threshold, mask_threshold=0.5, target_sizes=inp.get("original_sizes").tolist()
        )[0]
        sam3 = np.zeros((h, w), np.uint8)
        for mm in res.get("masks", []):
            b = np.asarray(mm.cpu().numpy()).astype(bool)
            if b.shape == (h, w):
                sam3[b] = 1

        comb = (our.astype(bool) | sam3.astype(bool)).astype(np.uint8)

        for key, pred in (("our", our), ("sam3", sam3), ("comb", comb)):
            iou, rec, prec, g, p = stats(gt, pred)
            agg[key]["iou"].append(iou)
            agg[key]["rec"].append(rec)
            agg[key]["prec"].append(prec)
            if has_gt and p == 0:
                miss[key] += 1
        if has_gt:
            gt_pos += 1
        print(
            f"[{idx + 1}/{len(images)}] {ip.stem[-9:]} gt={'Y' if has_gt else '-'} "
            f"our_rec={stats(gt, our)[1]:.2f} sam3_rec={stats(gt, sam3)[1]:.2f} comb_rec={stats(gt, comb)[1]:.2f}",
            flush=True,
        )

    print("\n==== SUMMARY (val, muddy class) ====", flush=True)
    print(f"images with GT: {gt_pos}/{len(images)}", flush=True)
    print(f"{'method':<8} {'mIoU':>7} {'recall':>7} {'prec':>7} {'miss(GT,0det)':>14}", flush=True)
    for key in ("our", "sam3", "comb"):
        print(
            f"{key:<8} {nanmean(agg[key]['iou']):>7.3f} {nanmean(agg[key]['rec']):>7.3f} "
            f"{nanmean(agg[key]['prec']):>7.3f} {miss[key]:>14}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
