from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ds = ROOT / "datasets" / "hakpa_sam3_pseudo"
lbl = ds / "labels"
ov = ds / "overlays"

pos = [p.stem for p in sorted(lbl.glob("*.txt")) if p.stat().st_size > 0]
print("pos count:", len(pos), flush=True)
idxs = np.linspace(0, len(pos) - 1, 12).astype(int)
sel = [pos[i] for i in idxs]

rows, row = [], []
for name in sel:
    im = cv2.imread(str(ov / f"{name}.jpg"))
    if im is None:
        im = np.zeros((270, 480, 3), np.uint8)
    im = cv2.resize(im, (480, 270))
    row.append(im)
    if len(row) == 4:
        rows.append(np.hstack(row))
        row = []
if row:
    while len(row) < 4:
        row.append(np.zeros((270, 480, 3), np.uint8))
    rows.append(np.hstack(row))
grid = np.vstack(rows)
out = ROOT / "outputs" / "_pseudo_quality.jpg"
cv2.imwrite(str(out), grid)
print("saved", out, grid.shape, "samples:", sel, flush=True)
