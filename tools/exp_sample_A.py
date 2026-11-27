from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
LBL = ROOT / "datasets" / "hakpa_sam3_pseudo" / "labels"
OUT = ROOT / "outputs" / "sample_A"
(OUT / "overlays").mkdir(parents=True, exist_ok=True)

MUDDY = (200, 90, 255)


def smooth_mask(mask, close=15, blur=15):
    m = (np.asarray(mask).astype(np.uint8)) * 255
    if close > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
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
        cnts, _ = cv2.findContours((mask.astype(np.uint8)) * 255,
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
    if not pos:
        raise SystemExit("no positive labels found")
    idxs = np.linspace(0, len(pos) - 1, 30).astype(int)
    sel = sorted(set(pos[i] for i in idxs))
    print(f"selected {len(sel)} of {len(pos)} pos frames", flush=True)

    print("loading SAM3 ...", flush=True)
    model = Sam3Model.from_pretrained("facebook/sam3").to("cpu")
    model.eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")

    cells = []
    for k, name in enumerate(sel):
        bgr = cv2.imread(str(IMG / f"{name}.jpg"))
        if bgr is None:
            continue
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        inp = proc(images=pil, text="muddy water", return_tensors="pt")
        with torch.no_grad():
            o = model(**inp)
        res = proc.post_process_instance_segmentation(
            o, threshold=0.1, mask_threshold=0.3,
            target_sizes=inp["original_sizes"].tolist())[0]
        masks = res.get("masks", [])
        h, w = bgr.shape[:2]
        u = np.zeros((h, w), bool)
        for mm in masks:
            b = np.asarray(mm.cpu().numpy()).astype(bool)
            if b.shape != (h, w):
                b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            u |= b
        sm = smooth_mask(u) if u.any() else u
        ov = overlay(bgr, sm, name)
        cv2.imwrite(str(OUT / "overlays" / f"{name}.jpg"), ov)
        cells.append(cv2.resize(ov, (384, 236)))
        print(f"[{k + 1}/{len(sel)}] {name} area={float(sm.mean()) * 100:.1f}%", flush=True)

    while len(cells) % 5 != 0:
        cells.append(np.zeros((236, 384, 3), np.uint8))
    rows = [np.hstack(cells[r:r + 5]) for r in range(0, len(cells), 5)]
    grid = np.vstack(rows)
    cv2.imwrite(str(OUT / "sample_A_grid.jpg"), grid)
    print(f"saved grid {grid.shape} -> {OUT / 'sample_A_grid.jpg'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
