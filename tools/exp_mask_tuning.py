from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MUDDY = (200, 90, 255)
IMG_DIR = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
OUT = ROOT / "outputs" / "experiments" / "mask_tuning"
OUT.mkdir(parents=True, exist_ok=True)

FRAMES = ["hakpa_ch01_00115", "hakpa_ch01_00150"]


def smooth_mask(mask, dilate=0, close=9, blur=0):
    m = (np.asarray(mask).astype(np.uint8)) * 255
    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
        m = cv2.dilate(m, k)
    if close > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    if blur > 0:
        b = blur | 1
        m = cv2.GaussianBlur(m, (b, b), 0)
        m = (m > 127).astype(np.uint8) * 255
    return m > 0


def overlay(bgr, mask, label, angular=False, eps_frac=0.0025):
    out = bgr.copy()
    h, w = out.shape[:2]
    m = (mask.astype(np.uint8)) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    draw = []
    if angular:
        for c in cnts:
            eps = eps_frac * cv2.arcLength(c, True)
            draw.append(cv2.approxPolyDP(c, eps, True))
    else:
        draw = list(cnts)
    fill = out.copy()
    cv2.fillPoly(fill, draw, MUDDY)
    cv2.addWeighted(fill, 0.45, out, 0.55, 0, out)
    cv2.polylines(out, draw, True, (255, 255, 255), 2, cv2.LINE_AA)
    area = float(mask.mean()) * 100.0
    bar = cv2.copyMakeBorder(out, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(bar, f"{label}  area={area:.1f}%", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return bar


def main() -> int:
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    print("loading SAM3 ...", flush=True)
    model = Sam3Model.from_pretrained("facebook/sam3").to("cpu")
    model.eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")

    def union_for(pil, text, mthr):
        inp = proc(images=pil, text=text, return_tensors="pt")
        with torch.no_grad():
            o = model(**inp)
        res = proc.post_process_instance_segmentation(
            o, threshold=0.1, mask_threshold=mthr,
            target_sizes=inp["original_sizes"].tolist())[0]
        masks = res.get("masks", [])
        h, w = pil.height, pil.width
        u = np.zeros((h, w), bool)
        for mm in masks:
            b = np.asarray(mm.cpu().numpy()).astype(bool)
            if b.shape != (h, w):
                b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            u |= b
        return u, len(masks)

    for name in FRAMES:
        p = IMG_DIR / f"{name}.jpg"
        bgr = cv2.imread(str(p))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        print(f"== {name} ==", flush=True)

        # forward caches (per text)
        um05, _ = union_for(pil, "muddy water", 0.5)
        um03, _ = union_for(pil, "muddy water", 0.3)
        um025, _ = union_for(pil, "muddy water", 0.25)
        uf04, _ = union_for(pil, "flooded road", 0.4)
        uf03, _ = union_for(pil, "flooded road", 0.3)

        panels = [
            overlay(bgr, um05, "1) muddy mthr0.5 (current, angular)", angular=True),
            overlay(bgr, um03, "2) muddy mthr0.3 (raw)"),
            overlay(bgr, smooth_mask(um03, close=15, blur=15), "3) muddy mthr0.3 +smooth"),
            overlay(bgr, smooth_mask(uf04, close=15, blur=15), "4) flooded mthr0.4 +smooth"),
            overlay(bgr, smooth_mask(um03 | uf03, close=15, blur=15), "5) muddy+flood mthr0.3 +smooth"),
            overlay(bgr, smooth_mask(um025 | uf03, dilate=15, close=21, blur=21), "6) muddy+flood mthr0.25 +dilate+smooth"),
        ]
        ph, pw = panels[0].shape[:2]
        panels = [cv2.resize(x, (pw, ph)) for x in panels]
        row1 = np.hstack(panels[0:3])
        row2 = np.hstack(panels[3:6])
        grid = np.vstack([row1, row2])
        grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2))
        gp = OUT / f"{name}_grid.jpg"
        cv2.imwrite(str(gp), grid)
        print(f"saved {gp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
