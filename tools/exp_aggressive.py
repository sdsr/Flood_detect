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
OUT = ROOT / "outputs" / "experiments" / "aggressive"
OUT.mkdir(parents=True, exist_ok=True)
MUDDY = (200, 90, 255)

FRAMES = ["hakpa_ch01_00150"]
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
    bar = cv2.copyMakeBorder(out, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(bar, f"{label}  area={area:.1f}%", (8, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    return bar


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

    for name in FRAMES:
        bgr = cv2.imread(str(IMG / f"{name}.jpg"))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w = bgr.shape[:2]
        print(f"== {name}: forwarding {len(PROMPTS)} prompts ==", flush=True)
        outs = {p: forward(pil, p) for p in PROMPTS}

        m = ["muddy water"]
        m3 = ["muddy water", "flood", "flooded road"]
        m4 = PROMPTS
        panels = [
            overlay(bgr, smooth_mask(union(outs, m, 0.3, h, w)), "1) muddy mthr0.3 (A current)"),
            overlay(bgr, smooth_mask(union(outs, m, 0.2, h, w), dilate=15), "2) muddy mthr0.2 +dilate"),
            overlay(bgr, smooth_mask(union(outs, m3, 0.25, h, w)), "3) 3prompts mthr0.25"),
            overlay(bgr, smooth_mask(union(outs, m4, 0.2, h, w), dilate=15), "4) 4prompts mthr0.2 +dilate"),
            overlay(bgr, smooth_mask(union(outs, m4, 0.15, h, w), dilate=25, close=21, blur=21), "5) 4prompts mthr0.15 +dilate25"),
            overlay(bgr, smooth_mask(union(outs, m4, 0.15, h, w, ithr=0.05), dilate=25, close=21, blur=21), "6) 4prompts mthr0.15 thr0.05 (max)"),
        ]
        ph, pw = panels[0].shape[:2]
        panels = [cv2.resize(x, (pw, ph)) for x in panels]
        grid = np.vstack([np.hstack(panels[0:3]), np.hstack(panels[3:6])])
        grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2))
        gp = OUT / f"{name}_aggr.jpg"
        cv2.imwrite(str(gp), grid)
        print(f"saved {gp}", flush=True)
        del outs, panels, grid
        gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
