"""실험 C-1: 학파 비침수 구간(30:00 이후)에서 best 모델의 오검출 프레임을 채굴한다.

SAM3 50프레임 스윕 기준 30:00 이후는 3채널 모두 검출 0(비침수 확정 구간).
여기서 best 모델이 검출하는 프레임 = hard negative 후보.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
OUT = ROOT / "outputs" / "experiments" / "19_hard_negatives"
MODEL = ROOT / "models" / "flood_seg" / "yeongildae_manual_bg30_yolo11n_aug_e120_best.pt"


def union_mask(result, h, w):
    if result.masks is None or len(result.masks.data) == 0:
        return np.zeros((h, w), bool)
    u = np.zeros((h, w), bool)
    for m in result.masks.data.cpu().numpy():
        u |= cv2.resize(m.astype(np.float32), (w, h)) > 0.5
    return u


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    cands = []
    for ch in ("ch01", "ch02", "ch03"):
        for idx in range(365, 480, 5):
            p = IMG / f"hakpa_{ch}_{idx:05d}.jpg"
            if not p.exists():
                continue
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            r = model.predict(im, imgsz=512, conf=0.25, device="cpu", verbose=False)[0]
            u = union_mask(r, h, w)
            area = float(u.mean() * 100)
            if area > 0.3:
                cands.append((area, p, u))
                print(f"  FP: {p.stem} area={area:.1f}%")
    cands.sort(key=lambda t: -t[0])
    top = cands[:20]
    print(f"candidates={len(cands)}, using top {len(top)}")

    with open(OUT / "selected.txt", "w", encoding="utf-8") as f:
        for area, p, _ in top:
            f.write(f"{p.name}\t{area:.2f}\n")

    cells = []
    for area, p, u in top:
        im = cv2.imread(str(p))
        im[u] = (0.45 * np.array((0, 0, 255)) + 0.55 * im[u]).astype(np.uint8)
        cv2.rectangle(im, (0, 0), (im.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(im, f"{p.stem[-10:]} {area:.1f}%", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cells.append(cv2.resize(im, (480, 270)))
    while len(cells) % 5:
        cells.append(np.zeros((270, 480, 3), np.uint8))
    rows = [np.hstack(cells[i:i + 5]) for i in range(0, len(cells), 5)]
    cv2.imwrite(str(OUT / "grid.jpg"), np.vstack(rows))
    print(f"saved: {OUT / 'grid.jpg'}")


if __name__ == "__main__":
    main()
