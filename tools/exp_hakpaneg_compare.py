"""실험 C-3: hard-negative 재학습 전/후 모델을 학파에서 비교.

- FP 세트: 비침수 확정 구간(idx 365~479, 5 간격, 3채널) - 오검출 감소 확인
- 침수 세트: ch01 90~97, ch03 78~85 - 진짜 침수 검출이 유지되는지 확인
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
OUT = ROOT / "outputs" / "experiments" / "22_hakpaneg_compare"
OLD = ROOT / "models" / "flood_seg" / "yeongildae_manual_bg30_yolo11n_aug_e120_best.pt"
NEW = ROOT / "models" / "flood_seg" / "yeongildae_bg30_hakpaneg20_yolo11n_e120_best.pt"


def union_area(model, im):
    h, w = im.shape[:2]
    r = model.predict(im, imgsz=512, conf=0.25, device="cpu", verbose=False)[0]
    if r.masks is None or len(r.masks.data) == 0:
        return np.zeros((h, w), bool)
    u = np.zeros((h, w), bool)
    for m in r.masks.data.cpu().numpy():
        u |= cv2.resize(m.astype(np.float32), (w, h)) > 0.5
    return u


def overlay(img, mask, color, alpha=0.45):
    out = img.copy()
    out[mask] = (alpha * np.array(color) + (1 - alpha) * out[mask]).astype(np.uint8)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old_m, new_m = YOLO(str(OLD)), YOLO(str(NEW))

    fp_paths = []
    for ch in ("ch01", "ch02", "ch03"):
        for idx in range(365, 480, 5):
            p = IMG / f"hakpa_{ch}_{idx:05d}.jpg"
            if p.exists():
                fp_paths.append(p)
    flood_paths = [IMG / f"hakpa_ch01_{i:05d}.jpg" for i in range(90, 98)] + \
                  [IMG / f"hakpa_ch03_{i:05d}.jpg" for i in range(78, 86)]
    flood_paths = [p for p in flood_paths if p.exists()]

    results = {}
    for name, paths in (("FP(비침수)", fp_paths), ("FLOOD(침수)", flood_paths)):
        rows = []
        for p in paths:
            im = cv2.imread(str(p))
            ao = union_area(old_m, im).mean() * 100
            an = union_area(new_m, im).mean() * 100
            rows.append((p, ao, an))
        results[name] = rows
        o_areas = np.array([r[1] for r in rows])
        n_areas = np.array([r[2] for r in rows])
        o_det = int((o_areas > 0.3).sum())
        n_det = int((n_areas > 0.3).sum())
        print(f"[{name}] frames={len(rows)}")
        print(f"  old: det_frames={o_det}  mean_area={o_areas.mean():.2f}%")
        print(f"  new: det_frames={n_det}  mean_area={n_areas.mean():.2f}%")

    # 그리드: FP 상위 5(old 기준) + 침수 5
    fp_sorted = sorted(results["FP(비침수)"], key=lambda r: -r[1])[:5]
    fl_sel = results["FLOOD(침수)"][::2][:5]
    rows_img = []
    for p, ao, an in fp_sorted + fl_sel:
        im = cv2.imread(str(p))
        mo = union_area(old_m, im)
        mn = union_area(new_m, im)
        a = overlay(im, mo, (0, 0, 255))
        b = overlay(im, mn, (0, 200, 0))
        for img_, tag, ar in ((a, "OLD", ao), (b, "NEW+hardneg", an)):
            cv2.rectangle(img_, (0, 0), (img_.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(img_, f"{p.stem[-10:]} {tag} {ar:.1f}%", (8, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        rows_img.append(np.hstack([cv2.resize(a, (640, 360)), cv2.resize(b, (640, 360))]))
    cv2.imwrite(str(OUT / "grid.jpg"), np.vstack(rows_img))
    print(f"saved: {OUT / 'grid.jpg'}")


if __name__ == "__main__":
    main()
