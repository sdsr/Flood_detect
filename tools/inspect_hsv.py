from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"


def stats(hsv, y0, y1, x0, x1, name):
    h, w = hsv.shape[:2]
    roi = hsv[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
    H = roi[:, :, 0].reshape(-1)
    S = roi[:, :, 1].reshape(-1)
    V = roi[:, :, 2].reshape(-1)

    def p(a):
        return f"med={np.median(a):3.0f} p10={np.percentile(a, 10):3.0f} p90={np.percentile(a, 90):3.0f}"

    print(f"[{name:14s}] H({p(H)})  S({p(S)})  V({p(V)})", flush=True)


def main():
    # 00153: muddy flood scene
    img = cv2.imread(str(IMG / "hakpa_ch03_00153.jpg"))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    print("== ch03_00153 (muddy flood) ==", flush=True)
    stats(hsv, 0.45, 0.60, 0.42, 0.60, "center_mud")
    stats(hsv, 0.30, 0.45, 0.62, 0.80, "right_mud")
    stats(hsv, 0.40, 0.55, 0.05, 0.20, "left_mud")

    # 00446: wet gray road (no flood)
    img2 = cv2.imread(str(IMG / "hakpa_ch03_00446.jpg"))
    hsv2 = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)
    print("== ch03_00446 (wet gray road) ==", flush=True)
    stats(hsv2, 0.55, 0.70, 0.30, 0.55, "wet_road_mid")
    stats(hsv2, 0.70, 0.85, 0.40, 0.70, "wet_road_low")
    stats(hsv2, 0.30, 0.42, 0.55, 0.80, "wet_road_far")

    # 00056: wet reflective road (no flood)
    img3 = cv2.imread(str(IMG / "hakpa_ch01_00056.jpg"))
    hsv3 = cv2.cvtColor(img3, cv2.COLOR_BGR2HSV)
    print("== ch01_00056 (wet reflective) ==", flush=True)
    stats(hsv3, 0.60, 0.75, 0.30, 0.60, "wet_refl_mid")
    stats(hsv3, 0.45, 0.58, 0.30, 0.55, "wet_refl_up")


if __name__ == "__main__":
    main()
