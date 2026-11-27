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
OUT = ROOT / "outputs" / "experiments" / "water_compare"
OUT.mkdir(parents=True, exist_ok=True)
MUDDY = (200, 90, 255)

WATER_F = "hakpa_ch01_00150"
NOWATER_F = "hakpa_ch01_00000"
PROMPTS = ["muddy water", "flood", "flooded road", "water"]


def smooth_mask(mask, dilate=0, close=15, blur=15):
    m = (np.asarray(mask).astype(np.uint8)) * 255
    if dilate > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)))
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
    bar = cv2.copyMakeBorder(out, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(bar, f"{label}  area={area:.1f}%", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return bar


def add_header(col, text):
    hd = np.zeros((46, col.shape[1], 3), np.uint8)
    cv2.putText(hd, text, (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([hd, col])


def main() -> int:
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    print("loading SAM3 ...", flush=True)
    model = Sam3Model.from_pretrained("facebook/sam3").to("cpu")
    model.eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")

    def forward(pil, text):
        inp = proc(images=pil, text=text, return_tensors="pt")
        with torch.no_grad():
            o = model(**inp)
        return o, inp["original_sizes"].tolist()

    def union(outs, plist, mthr, h, w, ithr=0.1):
        u = np.zeros((h, w), bool)
        for p in plist:
            o, sizes = outs[p]
            res = proc.post_process_instance_segmentation(
                o, threshold=ithr, mask_threshold=mthr, target_sizes=sizes)[0]
            for mm in res.get("masks", []):
                b = np.asarray(mm.cpu().numpy()).astype(bool)
                if b.shape != (h, w):
                    b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                u |= b
        return u

    M = ["muddy water"]
    M3 = ["muddy water", "flood", "flooded road"]
    M4 = PROMPTS
    configs = [
        ("1) muddy mthr0.3 (A)", M, 0.3, 0, 0.1),
        ("2) muddy mthr0.2 +dil", M, 0.2, 15, 0.1),
        ("3) 3prompt mthr0.25", M3, 0.25, 0, 0.1),
        ("4) 4prompt mthr0.2 +dil", M4, 0.2, 15, 0.1),
        ("5) 4prompt mthr0.15 +dil25", M4, 0.15, 25, 0.1),
        ("6) 4prompt mthr0.15 thr0.05", M4, 0.15, 25, 0.05),
    ]

    def frame_column(fname):
        bgr = cv2.imread(str(IMG / f"{fname}.jpg"))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w = bgr.shape[:2]
        outs = {p: forward(pil, p) for p in PROMPTS}
        panels = []
        for (cname, plist, mthr, dil, ithr) in configs:
            u = union(outs, plist, mthr, h, w, ithr)
            sm = smooth_mask(u, dilate=dil) if u.any() else u
            panels.append(overlay(bgr, sm, cname))
            print(f"  {fname} {cname} area={float(sm.mean()) * 100:.1f}%", flush=True)
        del outs
        gc.collect()
        return np.vstack(panels)

    print("== WATER column ==", flush=True)
    col_w = add_header(frame_column(WATER_F), f"WATER  ({WATER_F})")
    print("== NO-WATER column ==", flush=True)
    col_n = add_header(frame_column(NOWATER_F), f"NO-WATER  ({NOWATER_F})")

    grid = np.hstack([col_w, col_n])
    grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2))
    gp = OUT / "water_vs_nowater.jpg"
    cv2.imwrite(str(gp), grid)
    print(f"saved {gp} {grid.shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
