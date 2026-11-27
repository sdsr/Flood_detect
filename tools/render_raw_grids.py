from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

_ap = argparse.ArgumentParser()
_ap.add_argument("--raw", default="raw_masks")
_ap.add_argument("--out", default="final_check")
_ap.add_argument("--open-k", type=int, default=0)
_ap.add_argument("--dilate", type=int, default=11)
_ap.add_argument("--close", type=int, default=21)
_A = _ap.parse_args()

IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
RAW = ROOT / "outputs" / "experiments" / _A.raw
OUT = ROOT / "outputs" / "experiments" / _A.out
(OUT / "water").mkdir(parents=True, exist_ok=True)
(OUT / "nowater").mkdir(parents=True, exist_ok=True)

MUDDY = (200, 90, 255)


def smooth_mask(mask, close=21, blur=15, open_k=0, dilate=11):
    m = (np.asarray(mask).astype(np.uint8)) * 255
    if open_k > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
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
    bar = cv2.copyMakeBorder(out, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(bar, f"{label}  area={area:.1f}%", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return bar


def grid_of(group):
    files = sorted(RAW.glob(f"{group}__*.npy"))
    cells = []
    for f in files:
        n = f.stem.split("__", 1)[1]
        bgr = cv2.imread(str(IMG / f"{n}.jpg"))
        m = np.load(f)
        m = smooth_mask(m, open_k=_A.open_k, dilate=_A.dilate, close=_A.close) if m.any() else m
        ov = overlay(bgr, m, n.replace("hakpa_", ""))
        cv2.imwrite(str(OUT / group / f"{n}.jpg"), ov)
        cells.append(cv2.resize(ov, (384, 236)))
        print(f"  {group} {n} area={float(m.mean()) * 100:.1f}%", flush=True)
    while len(cells) % 5 != 0:
        cells.append(np.zeros((236, 384, 3), np.uint8))
    rows = [np.hstack(cells[r:r + 5]) for r in range(0, len(cells), 5)]
    g = np.vstack(rows)
    cv2.imwrite(str(OUT / f"{group}_grid.jpg"), g)
    print(f"saved {group}_grid.jpg", flush=True)


def main() -> int:
    print(f"raw={_A.raw} open={_A.open_k} dilate={_A.dilate} close={_A.close}", flush=True)
    print("== WATER ==", flush=True)
    grid_of("water")
    print("== NO-WATER ==", flush=True)
    grid_of("nowater")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
