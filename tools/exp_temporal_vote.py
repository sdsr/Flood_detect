"""실험 B: 고정 카메라 시간적 다수결(majority voting)로 오검출 억제 확인.

학파 ch01 침수 구간 연속 프레임(5초 간격)에 best 모델을 돌리고,
인접 3프레임 다수결(>=2) 마스크와 원본 마스크를 비교한다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
OUT = ROOT / "outputs" / "experiments" / "18_temporal_vote_hakpa"
MODEL = ROOT / "models" / "flood_seg" / "yeongildae_manual_bg30_yolo11n_aug_e120_best.pt"
RAW_COLOR = (0, 0, 255)
VOTE_COLOR = (255, 160, 0)


def union_mask(result, h, w):
    if result.masks is None or len(result.masks.data) == 0:
        return np.zeros((h, w), bool)
    u = np.zeros((h, w), bool)
    for m in result.masks.data.cpu().numpy():
        b = cv2.resize(m.astype(np.float32), (w, h)) > 0.5
        u |= b
    return u


def overlay(img, mask, color, alpha=0.45):
    out = img.copy()
    out[mask] = (alpha * np.array(color) + (1 - alpha) * out[mask]).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch", default="ch01")
    ap.add_argument("--start", type=int, default=90)
    ap.add_argument("--count", type=int, default=21)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    paths = [IMG / f"hakpa_{args.ch}_{i:05d}.jpg" for i in range(args.start, args.start + args.count)]
    paths = [p for p in paths if p.exists()]
    print(f"frames: {len(paths)} ({paths[0].stem} ~ {paths[-1].stem})")

    model = YOLO(str(MODEL))
    first = cv2.imread(str(paths[0]))
    H, W = first.shape[:2]

    masks = []
    for p in paths:
        im = cv2.imread(str(p))
        r = model.predict(im, imgsz=512, conf=args.conf, device="cpu", verbose=False)[0]
        masks.append(union_mask(r, H, W))
        print(f"  {p.stem}: raw area={masks[-1].mean() * 100:.1f}%")

    voted = []
    for i in range(len(masks)):
        lo, hi = max(0, i - 1), min(len(masks), i + 2)
        stack = np.stack(masks[lo:hi]).astype(np.uint8)
        need = 2 if (hi - lo) >= 2 else 1
        voted.append(stack.sum(axis=0) >= need)

    raw_areas = np.array([m.mean() * 100 for m in masks])
    vote_areas = np.array([m.mean() * 100 for m in voted])
    print(f"raw : mean={raw_areas.mean():.2f}%  std={raw_areas.std():.2f}")
    print(f"vote: mean={vote_areas.mean():.2f}%  std={vote_areas.std():.2f}")

    sel = np.linspace(1, len(paths) - 2, min(7, len(paths) - 2)).astype(int)
    rows = []
    for i in sel:
        im = cv2.imread(str(paths[i]))
        a = overlay(im, masks[i], RAW_COLOR)
        b = overlay(im, voted[i], VOTE_COLOR)
        for img_, tag, area in ((a, "RAW", raw_areas[i]), (b, "VOTE3", vote_areas[i])):
            cv2.rectangle(img_, (0, 0), (img_.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(img_, f"{paths[i].stem[-10:]} {tag} {area:.1f}%", (8, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(np.hstack([cv2.resize(a, (640, 360)), cv2.resize(b, (640, 360))]))
    grid = np.vstack(rows)
    cv2.imwrite(str(OUT / "grid.jpg"), grid)
    print(f"saved: {OUT / 'grid.jpg'}")


if __name__ == "__main__":
    main()
