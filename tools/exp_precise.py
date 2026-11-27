from __future__ import annotations

import gc
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
LBL = ROOT / "datasets" / "hakpa_sam3_pseudo" / "labels"
import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--mask-thr", type=float, default=0.40)
_ap.add_argument("--out", default="precise")
_ap.add_argument("--part", choices=["water", "nowater", "both"], default="both")
_A = _ap.parse_args()

OUT = ROOT / "outputs" / "experiments" / _A.out
(OUT / "water").mkdir(parents=True, exist_ok=True)
(OUT / "nowater").mkdir(parents=True, exist_ok=True)

MUDDY = (200, 90, 255)
PROMPTS = ["muddy water", "flood water"]
MASK_THR = _A.mask_thr
INST_THR = 0.1
MAX_AREA_FRAC = 0.85

GRAY_S_MAX = 20


def color_filter(bgr, mask):
    if not mask.any():
        return mask
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.int32)
    gray = s < GRAY_S_MAX
    keep = mask & (~gray)
    return keep


def smooth_mask(mask, close=15, blur=15, open_k=7):
    m = (np.asarray(mask).astype(np.uint8)) * 255
    if open_k > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    if close > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    if blur > 0:
        b = blur | 1
        m = cv2.GaussianBlur(m, (b, b), 0)
        m = (m > 127).astype(np.uint8) * 255
    return m > 0


def overlay(bgr, mask, label):
    out = bgr.copy()
    if mask.any():
        fill = out.copy()
        fill[mask] = MUDDY
        cv2.addWeighted(fill, 0.45, out, 0.55, 0, out)
        cnts, _ = cv2.findContours((mask.astype(np.uint8)) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.polylines(out, cnts, True, (255, 255, 255), 2, cv2.LINE_AA)
    area = float(mask.mean()) * 100.0
    bar = cv2.copyMakeBorder(out, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(bar, f"{label}  area={area:.1f}%", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return bar


def main() -> int:
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    pos = [p.stem for p in sorted(LBL.glob("*.txt")) if p.stat().st_size > 0]
    bg = [p.stem for p in sorted(LBL.glob("*.txt")) if p.stat().st_size == 0]
    sp = sorted(set(pos[i] for i in np.linspace(0, len(pos) - 1, 10).astype(int)))
    sb = sorted(set(bg[i] for i in np.linspace(0, len(bg) - 1, 10).astype(int)))
    print(f"PRECISE prompts={PROMPTS} mask_thr={MASK_THR} grayS<{GRAY_S_MAX} part={_A.part}", flush=True)
    print(f"water={len(sp)} nowater={len(sb)}", flush=True)

    print("loading SAM3 ...", flush=True)
    model = Sam3Model.from_pretrained("facebook/sam3").to("cpu")
    model.eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")

    def process(fname):
        bgr = cv2.imread(str(IMG / f"{fname}.jpg"))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w = bgr.shape[:2]
        u = np.zeros((h, w), bool)
        for text in PROMPTS:
            inp = proc(images=pil, text=text, return_tensors="pt")
            with torch.no_grad():
                o = model(**inp)
            res = proc.post_process_instance_segmentation(
                o, threshold=INST_THR, mask_threshold=MASK_THR,
                target_sizes=inp["original_sizes"].tolist())[0]
            pm = np.zeros((h, w), bool)
            for mm in res.get("masks", []):
                b = np.asarray(mm.cpu().numpy()).astype(bool)
                if b.shape != (h, w):
                    b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                pm |= b
            if float(pm.mean()) <= MAX_AREA_FRAC:
                u |= pm
            del o, res
        u = color_filter(bgr, u)
        sm = smooth_mask(u) if u.any() else u
        ov = overlay(bgr, sm, fname)
        gc.collect()
        return ov, float(sm.mean()) * 100.0

    def grid_of(names, title):
        cells = []
        for k, n in enumerate(names):
            ov, area = process(n)
            cv2.imwrite(str(OUT / title / f"{n}.jpg"), ov)
            cells.append(cv2.resize(ov, (384, 236)))
            print(f"  [{title}] {k + 1}/{len(names)} {n} area={area:.1f}%", flush=True)
        while len(cells) % 5 != 0:
            cells.append(np.zeros((236, 384, 3), np.uint8))
        rows = [np.hstack(cells[r:r + 5]) for r in range(0, len(cells), 5)]
        g = np.vstack(rows)
        cv2.imwrite(str(OUT / f"{title}_grid.jpg"), g)
        print(f"saved {title}_grid.jpg", flush=True)

    if _A.part in ("water", "both"):
        print("== WATER 10 ==", flush=True)
        grid_of(sp, "water")
    if _A.part in ("nowater", "both"):
        print("== NO-WATER 10 ==", flush=True)
        grid_of(sb, "nowater")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
