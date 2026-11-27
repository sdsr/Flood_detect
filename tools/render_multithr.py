from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_pseudo_dataset import mask_to_polygons, draw_overlay  # noqa: E402

IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
RAW = ROOT / "outputs" / "experiments" / "raw50"

ap = argparse.ArgumentParser()
ap.add_argument("--thr", type=float, required=True)
ap.add_argument("--dilate", type=int, default=0)
ap.add_argument("--close", type=int, default=15)
ap.add_argument("--eps", type=float, default=0.0018)
ap.add_argument("--min-area", type=float, default=0.004)
A = ap.parse_args()

OUT = ROOT / "outputs" / "experiments" / f"check50_thr{A.thr}"
(OUT / "water").mkdir(parents=True, exist_ok=True)
(OUT / "nowater").mkdir(parents=True, exist_ok=True)


def grid_of(group):
    files = sorted(RAW.glob(f"{A.thr}__{group}__*.npy"))
    cells = []
    pos = 0
    for f in files:
        n = f.stem.split("__", 2)[2]
        bgr = cv2.imread(str(IMG / f"{n}.jpg"))
        h, w = bgr.shape[:2]
        m = np.load(f)
        if A.dilate > 0 and m.any():
            m = cv2.dilate((m.astype(np.uint8)) * 255,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (A.dilate, A.dilate))) > 0
        polys = mask_to_polygons(m, w, h, A.min_area, eps_frac=A.eps, close_ksize=A.close) if m.any() else []
        if polys:
            pos += 1
        ov = draw_overlay(bgr, polys, f"{n.replace('hakpa_', '')} n={len(polys)}")
        cv2.imwrite(str(OUT / group / f"{n}.jpg"), ov)
        cells.append(cv2.resize(ov, (320, 196)))
    cols = 5
    while len(cells) % cols != 0:
        cells.append(np.zeros((196, 320, 3), np.uint8))
    rows = [np.hstack(cells[r:r + cols]) for r in range(0, len(cells), cols)]
    g = np.vstack(rows)
    cv2.imwrite(str(OUT / f"{group}_grid.jpg"), g)
    print(f"{group}: {len(files)} imgs, pos={pos}, saved {group}_grid.jpg", flush=True)


def main() -> int:
    print(f"thr={A.thr} dilate={A.dilate} close={A.close} eps={A.eps} min_area={A.min_area}", flush=True)
    grid_of("water")
    grid_of("nowater")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
