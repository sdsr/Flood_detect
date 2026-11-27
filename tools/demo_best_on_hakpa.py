"""현 best(수동라벨) 모델을 학파 프레임에 적용해 자동 라벨 가능성을 시각 확인."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
OUT = ROOT / "outputs" / "experiments" / "best_on_hakpa"


def overlay(img, masks, color=(0, 0, 255), alpha=0.45):
    out = img.copy()
    if masks is None:
        return out, 0.0
    h, w = img.shape[:2]
    union = np.zeros((h, w), dtype=bool)
    for m in masks:
        mm = cv2.resize(m.astype(np.float32), (w, h)) > 0.5
        union |= mm
    out[union] = (alpha * np.array(color) + (1 - alpha) * out[union]).astype(np.uint8)
    return out, float(union.mean() * 100.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "flood_seg" / "yeongildae_manual_bg30_yolo11n_aug_e120_best.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--out", default=str(OUT / "grid.jpg"))
    args = ap.parse_args()

    all_imgs = sorted(IMG.glob("*.jpg"))
    if not all_imgs:
        raise SystemExit(f"이미지 없음: {IMG}")

    prefer_keys = ["ch01_00100", "ch03_00153", "ch01_00056", "ch02_00080", "ch01_00060"]
    prefer = [p for p in all_imgs if any(k in p.stem for k in prefer_keys)]
    step = max(1, len(all_imgs) // 7)
    sample = all_imgs[::step]
    sel = list(dict.fromkeys(prefer + sample))[:10]

    model = YOLO(args.model)
    print(f"model={Path(args.model).name} conf={args.conf} frames={len(sel)}")

    cells = []
    for p in sel:
        img = cv2.imread(str(p))
        if img is None:
            continue
        r = model.predict(img, imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False)[0]
        masks = None if r.masks is None else r.masks.data.cpu().numpy()
        ov, area = overlay(img, masks)
        n = 0 if masks is None else len(masks)
        cv2.rectangle(ov, (0, 0), (ov.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(ov, f"{p.stem[-10:]} area={area:.1f}% n={n}", (6, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(cv2.resize(ov, (480, 270)))
        print(f"  {p.stem}: area={area:.1f}% n={n}")

    while len(cells) < 10:
        cells.append(np.zeros((270, 480, 3), dtype=np.uint8))
    rows = [np.hstack(cells[i:i + 5]) for i in range(0, 10, 5)]
    grid = np.vstack(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, grid)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
