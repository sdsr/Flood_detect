from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
RAW = ROOT / "outputs" / "experiments" / "raw_masks"
OUT = ROOT / "outputs" / "experiments" / "color_v2"
OUT.mkdir(parents=True, exist_ok=True)

MUDDY = (200, 90, 255)

VERSIONS = [
    ("raw", None),
    ("v1_old_S35V110", dict(s_max=35, v_min=110, warm=999)),
    ("v2_warm10", dict(s_max=35, v_min=110, warm=10)),
    ("v3_S40_warm6", dict(s_max=40, v_min=110, warm=6)),
    ("v4_warm10_V140", dict(s_max=40, v_min=140, warm=10)),
]

FRAMES = [
    ("water", "hakpa_ch03_00153", "MUDDY(keep)"),
    ("water", "hakpa_ch03_00446", "WET(remove)"),
    ("nowater", "hakpa_ch01_00220", "WET(remove)"),
    ("nowater", "hakpa_ch03_00397", "WET(remove)"),
]


def color_filter(bgr, mask, s_max, v_min, warm):
    if not mask.any():
        return mask
    b, g, r = cv2.split(bgr.astype(np.int16))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.int32)
    v = hsv[:, :, 2].astype(np.int32)
    is_warm = (r - b) >= warm
    gray_wet = (s < s_max) & (v > v_min) & (~is_warm)
    return mask & (~gray_wet)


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
    bar = cv2.copyMakeBorder(out, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(bar, f"{label}  {area:.1f}%", (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return bar


def main() -> int:
    missing = [f"{g}__{n}" for g, n, _ in FRAMES if not (RAW / f"{g}__{n}.npy").exists()]
    if missing:
        print(f"MISSING raw masks: {missing}", flush=True)
        return 1

    rows = []
    for g, n, tag in FRAMES:
        bgr = cv2.imread(str(IMG / f"{n}.jpg"))
        raw = np.load(RAW / f"{g}__{n}.npy")
        cells = []
        for vname, params in VERSIONS:
            m = raw.copy() if params is None else color_filter(bgr, raw, **params)
            m = smooth_mask(m) if m.any() else m
            ov = overlay(bgr, m, f"{vname}")
            cells.append(cv2.resize(ov, (340, 210)))
            print(f"{n} [{tag}] {vname}: area={float(m.mean()) * 100:.1f}%", flush=True)
        # left label strip
        strip = np.zeros((210, 120, 3), np.uint8)
        cv2.putText(strip, n[-5:], (6, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(strip, tag, (6, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack([strip] + cells))

    grid = np.vstack(rows)
    cv2.imwrite(str(OUT / "color_filter_compare.jpg"), grid)
    print(f"saved {OUT / 'color_filter_compare.jpg'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
