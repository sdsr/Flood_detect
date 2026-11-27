"""수동 라벨 30장(yeongildae_manual_flat30)을 GT로 여러 자동/반자동 방법의 마스크 IoU를 비교한다.

methods:
  yolo       : best YOLO(수동라벨 학습) 마스크 그대로 (완전자동, train 24장은 leakage 주의)
  yolo_sam2  : YOLO 박스 -> SAM2 박스 프롬프트 정밀화 (완전자동)
  sam2_gtbox : GT 성분 박스 -> SAM2 (사람이 박스만 그리는 반자동의 상한)
  sam3       : SAM3 텍스트(muddy water, flood water 합집합) thr 0.2/0.3/0.5

결과는 npz로 캐시하고 --summarize에서 표/그리드 생성(앙상블 포함).
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DS = ROOT / "datasets" / "yeongildae_manual_flat30"
OUT = ROOT / "outputs" / "experiments" / "21_match_manual"
MASKS = OUT / "masks"
BEST_YOLO = ROOT / "models" / "flood_seg" / "yeongildae_manual_bg30_yolo11n_aug_e120_best.pt"
SAM2_W = ROOT / "sam2_b.pt"
VAL_STEMS = {
    "yeongildae_00034_00171000ms", "yeongildae_00039_00196000ms", "yeongildae_00044_00221000ms",
    "yeongildae_00064_00321000ms", "yeongildae_00084_00421000ms", "yeongildae_00176_00881000ms",
}
GT_COLOR = (80, 220, 80)


def load_items():
    items = []
    for img in sorted((DS / "images").glob("*.jpg")):
        lbl = DS / "labels" / (img.stem + ".txt")
        items.append((img, lbl))
    return items


def gt_mask(lbl_path: Path, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 7 or p[0] != "1":
            continue
        c = [float(v) for v in p[1:]]
        pts = np.array([[int(c[i] * w), int(c[i + 1] * h)] for i in range(0, len(c) - 1, 2)], np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m


def gt_boxes(mask: np.ndarray, pad_frac: float = 0.04, min_area: int = 300):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    h, w = mask.shape
    boxes = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, bw, bh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        px, py = bw * pad_frac, bh * pad_frac
        boxes.append([max(0, x - px), max(0, y - py), min(w - 1, x + bw + px), min(h - 1, y + bh + py)])
    return boxes


def union_from_result(r, h, w):
    u = np.zeros((h, w), bool)
    if r.masks is None:
        return u
    for m in r.masks.data.cpu().numpy():
        u |= cv2.resize(m.astype(np.float32), (w, h)) > 0.5
    return u


def save_masks(name: str, d: dict):
    MASKS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MASKS / f"{name}.npz", **{k: v.astype(np.uint8) for k, v in d.items()})
    print(f"saved masks: {name} ({len(d)})", flush=True)


def run_yolo(items):
    from ultralytics import YOLO
    det = YOLO(str(BEST_YOLO))
    masks, boxes_map = {}, {}
    for img, _ in items:
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        r = det.predict(im, imgsz=512, conf=0.25, classes=[1], device="cpu", verbose=False)[0]
        masks[img.stem] = union_from_result(r, h, w)
        bb = [] if r.boxes is None else r.boxes.xyxy.cpu().numpy().tolist()
        boxes_map[img.stem] = bb
        print(f"  yolo {img.stem}: n={len(bb)} area={masks[img.stem].mean() * 100:.1f}%", flush=True)
    save_masks("yolo", masks)
    np.savez_compressed(MASKS / "yolo_boxes.npz", **{k: np.array(v, dtype=np.float32).reshape(-1, 4) for k, v in boxes_map.items()})
    return masks


def run_sam2(items, box_source: str):
    from ultralytics import SAM
    sam = SAM(str(SAM2_W))
    if box_source == "yolo":
        zz = np.load(MASKS / "yolo_boxes.npz")
        get_boxes = lambda img, g: zz[img.stem].tolist()  # noqa: E731
        name = "yolo_sam2"
    else:
        get_boxes = lambda img, g: gt_boxes(g)  # noqa: E731
        name = "sam2_gtbox"
    masks = {}
    for img, lbl in items:
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        g = gt_mask(lbl, h, w)
        bb = get_boxes(img, g)
        if not bb:
            masks[img.stem] = np.zeros((h, w), bool)
        else:
            r = sam(im, bboxes=bb, verbose=False)[0]
            masks[img.stem] = union_from_result(r, h, w)
        print(f"  {name} {img.stem}: boxes={len(bb)} area={masks[img.stem].mean() * 100:.1f}%", flush=True)
    save_masks(name, masks)
    return masks


def run_sam3(items, thrs=(0.2, 0.3, 0.5), prompts=("muddy water", "flood water")):
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    dev = "cpu"
    print("loading SAM3 ...", flush=True)
    sm = Sam3Model.from_pretrained("facebook/sam3").to(dev)
    sm.eval()
    sp = Sam3Processor.from_pretrained("facebook/sam3")
    per_thr = {t: {} for t in thrs}
    for i, (img, _) in enumerate(items):
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        acc = {t: np.zeros((h, w), bool) for t in thrs}
        for pr in prompts:
            inp = sp(images=pil, text=pr, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = sm(**inp)
            sizes = inp.get("original_sizes").tolist()
            for t in thrs:
                res = sp.post_process_instance_segmentation(out, threshold=t, mask_threshold=0.5, target_sizes=sizes)[0]
                for mm in res.get("masks", []):
                    b = np.asarray(mm.cpu().numpy()).astype(bool)
                    if b.shape != (h, w):
                        b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    acc[t] |= b
            del inp, out
            gc.collect()
        for t in thrs:
            per_thr[t][img.stem] = acc[t]
        print(f"  sam3 {i + 1}/{len(items)} {img.stem}: " + " ".join(f"t{t}={acc[t].mean() * 100:.1f}%" for t in thrs), flush=True)
    for t in thrs:
        save_masks(f"sam3_t{int(t * 100):02d}", per_thr[t])


def summarize(items):
    files = sorted(MASKS.glob("*.npz"))
    methods = [f.stem for f in files if f.stem != "yolo_boxes"]
    data = {m: dict(np.load(MASKS / f"{m}.npz")) for m in methods}

    first = cv2.imread(str(items[0][0]))
    H, W = first.shape[:2]
    gts = {img.stem: gt_mask(lbl, H, W).astype(bool) for img, lbl in items}

    if "yolo" in data and "sam3_t30" in data:
        data["ens_yolo_or_sam3t30"] = {s: (data["yolo"][s].astype(bool) | data["sam3_t30"][s].astype(bool)).astype(np.uint8) for s in gts}
    if "yolo_sam2" in data and "sam3_t30" in data:
        data["ens_ysam2_or_sam3t30"] = {s: (data["yolo_sam2"][s].astype(bool) | data["sam3_t30"][s].astype(bool)).astype(np.uint8) for s in gts}
    methods = list(data.keys())

    import csv
    rows = []
    print(f"\n{'method':<22} {'mIoU':>6} {'mIoU(val6)':>10} {'recall':>7} {'prec':>6}")
    for m in methods:
        ious, ious_val, recs, precs = [], [], [], []
        for s, g in gts.items():
            p = data[m][s].astype(bool)
            inter = (g & p).sum()
            union = (g | p).sum()
            iou = inter / union if union else 1.0
            ious.append(iou)
            if s in VAL_STEMS:
                ious_val.append(iou)
            recs.append(inter / g.sum() if g.sum() else np.nan)
            precs.append(inter / p.sum() if p.sum() else np.nan)
        rows.append((m, np.mean(ious), np.mean(ious_val), np.nanmean(recs), np.nanmean(precs)))
        print(f"{m:<22} {rows[-1][1]:>6.3f} {rows[-1][2]:>10.3f} {rows[-1][3]:>7.3f} {rows[-1][4]:>6.3f}")

    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["method", "mean_iou_30", "mean_iou_val6", "mean_recall", "mean_precision"])
        for r in rows:
            wcsv.writerow([r[0], f"{r[1]:.4f}", f"{r[2]:.4f}", f"{r[3]:.4f}", f"{r[4]:.4f}"])

    show = [m for m in ("yolo", "yolo_sam2", "sam2_gtbox", "sam3_t30", "ens_yolo_or_sam3t30") if m in data]
    sel = np.linspace(0, len(items) - 1, 6).astype(int)
    grid_rows = []
    for i in sel:
        img_path, _ = items[i]
        s = img_path.stem
        im = cv2.imread(str(img_path))
        cells = []
        base = im.copy()
        cnts, _ = cv2.findContours(gts[s].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(base, cnts, -1, GT_COLOR, 3)
        cv2.rectangle(base, (0, 0), (base.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(base, f"GT {s[-16:]}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GT_COLOR, 2, cv2.LINE_AA)
        cells.append(cv2.resize(base, (480, 270)))
        for m in show:
            p = data[m][s].astype(bool)
            ov = im.copy()
            ov[p] = (0.5 * np.array((255, 90, 200)) + 0.5 * ov[p]).astype(np.uint8)
            cv2.drawContours(ov, cnts, -1, GT_COLOR, 2)
            inter = (gts[s] & p).sum()
            union = (gts[s] | p).sum()
            iou = inter / union if union else 1.0
            cv2.rectangle(ov, (0, 0), (ov.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(ov, f"{m} IoU={iou:.2f}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cells.append(cv2.resize(ov, (480, 270)))
        grid_rows.append(np.hstack(cells))
    cv2.imwrite(str(OUT / "grid.jpg"), np.vstack(grid_rows))
    print(f"saved: {OUT / 'grid.jpg'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="", help="comma list: yolo,yolo_sam2,sam2_gtbox,sam3")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    items = load_items()
    print(f"GT frames: {len(items)}")

    wanted = [m for m in args.methods.split(",") if m]
    if "yolo" in wanted:
        run_yolo(items)
    if "yolo_sam2" in wanted:
        run_sam2(items, "yolo")
    if "sam2_gtbox" in wanted:
        run_sam2(items, "gt")
    if "sam3" in wanted:
        run_sam3(items)
    if args.summarize:
        summarize(items)


if __name__ == "__main__":
    main()
