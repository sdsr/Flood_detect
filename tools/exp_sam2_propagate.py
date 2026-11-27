"""실험 A: SAM2 비디오 전파로 수동 라벨 1장을 시드로 나머지 프레임에 전파, 수동 라벨과 IoU 비교.

수동 라벨 30장(yeongildae_manual_5s_labeled30, class1=muddy_water)을 시간순 정렬,
GT 면적 최대 프레임을 시드로 SAM2VideoPredictor(points prompt)로 양방향 전파한다.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DS = ROOT / "datasets" / "yeongildae_manual_5s_labeled30"
OUT = ROOT / "outputs" / "experiments" / "17_sam2_propagation"
SAM2_W = ROOT / "sam2_b.pt"
GT_COLOR = (80, 220, 80)
PRED_COLOR = (255, 90, 200)


def collect_frames():
    items = []
    for split in ("train", "val"):
        for img in sorted((DS / split / "images").glob("*.jpg")):
            lbl = DS / split / "labels" / (img.stem + ".txt")
            ms = int(img.stem.split("_")[-1].replace("ms", ""))
            items.append((ms, img, lbl))
    items.sort(key=lambda t: t[0])
    return items


def gt_mask(lbl_path: Path, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    if not lbl_path.exists():
        return m
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 7 or p[0] != "1":
            continue
        c = [float(v) for v in p[1:]]
        pts = np.array([[int(c[i] * w), int(c[i + 1] * h)] for i in range(0, len(c) - 1, 2)], np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m


def seed_points(mask: np.ndarray, max_pts: int = 3, min_area: int = 300):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    comps = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    comps.sort(reverse=True)
    pts = []
    for _, idx in comps[:max_pts]:
        comp = (labels == idx).astype(np.uint8)
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(dist.argmax()), dist.shape)
        pts.append([int(x), int(y)])
    return pts


def write_video(frames, path: Path, size):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2, size)
    for _, img_path, _ in frames:
        im = cv2.imread(str(img_path))
        if im.shape[1::-1] != size:
            im = cv2.resize(im, size)
        vw.write(im)
    vw.release()


def run_pass(video_path: Path, points, labels_, imgsz: int):
    from ultralytics.models.sam import SAM2VideoPredictor

    overrides = dict(conf=0.25, task="segment", mode="predict", imgsz=imgsz,
                     model=str(SAM2_W), save=False, verbose=False)
    predictor = SAM2VideoPredictor(overrides=overrides)
    results = predictor(source=str(video_path), points=points, labels=labels_)
    masks = []
    for r in results:
        if r.masks is None or len(r.masks.data) == 0:
            masks.append(None)
        else:
            u = None
            for m in r.masks.data.cpu().numpy():
                b = m > 0.5
                u = b if u is None else (u | b)
            masks.append(u)
    return masks


def to_full(mask, h, w):
    if mask is None:
        return np.zeros((h, w), bool)
    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = collect_frames()
    print(f"labeled frames: {len(frames)}")

    first = cv2.imread(str(frames[0][1]))
    H, W = first.shape[:2]

    gts = {img.stem: gt_mask(lbl, H, W) for _, img, lbl in frames}
    areas = {s: int(m.sum()) for s, m in gts.items()}
    seed_i = max(range(len(frames)), key=lambda i: areas[frames[i][1].stem])
    seed_stem = frames[seed_i][1].stem
    pts = seed_points(gts[seed_stem])
    print(f"seed: {seed_stem} area={areas[seed_stem]}px points={pts}")

    fwd = frames[seed_i:]
    bwd = frames[: seed_i + 1][::-1]
    tmp_f = OUT / "_fwd.mp4"
    tmp_b = OUT / "_bwd.mp4"
    write_video(fwd, tmp_f, (W, H))
    write_video(bwd, tmp_b, (W, H))

    labels_ = [1] * len(pts)
    print(f"forward pass: {len(fwd)} frames ...", flush=True)
    m_f = run_pass(tmp_f, pts, labels_, 1024)
    print(f"backward pass: {len(bwd)} frames ...", flush=True)
    m_b = run_pass(tmp_b, pts, labels_, 1024)

    preds = {}
    for (_, img, _), m in zip(bwd, m_b):
        preds[img.stem] = to_full(m, H, W)
    for (_, img, _), m in zip(fwd, m_f):
        preds[img.stem] = to_full(m, H, W)  # forward 우선(시드 중복 덮어씀)

    rows = []
    for _, img, _ in frames:
        s = img.stem
        g = gts[s].astype(bool)
        p = preds.get(s, np.zeros((H, W), bool))
        inter = (g & p).sum()
        union = (g | p).sum()
        iou = inter / union if union else 1.0
        rows.append((s, areas[s] / (H * W) * 100, p.mean() * 100, iou))
        print(f"  {s}: gt={rows[-1][1]:.1f}% pred={rows[-1][2]:.1f}% IoU={iou:.3f}")

    ious = [r[3] for r in rows]
    print(f"mean IoU = {np.mean(ious):.3f}  (n={len(ious)})")

    with open(OUT / "iou.csv", "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["stem", "gt_area_pct", "pred_area_pct", "iou"])
        wcsv.writerows(rows)
        wcsv.writerow(["MEAN", "", "", f"{np.mean(ious):.4f}"])

    # 시각화 그리드: 시간 균등 10장, GT 윤곽(초록) + 전파 마스크(마젠타)
    sel = np.linspace(0, len(frames) - 1, min(10, len(frames))).astype(int)
    cells = []
    for i in sel:
        _, img_path, _ = frames[i]
        s = img_path.stem
        im = cv2.imread(str(img_path))
        p = preds.get(s)
        ov = im.copy()
        ov[p] = (0.5 * np.array(PRED_COLOR) + 0.5 * ov[p]).astype(np.uint8)
        cnts, _ = cv2.findContours(gts[s], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, GT_COLOR, 3)
        iou = rows[i][3]
        tag = " (SEED)" if s == seed_stem else ""
        cv2.rectangle(ov, (0, 0), (ov.shape[1], 44), (0, 0, 0), -1)
        cv2.putText(ov, f"{s[-16:]}  IoU={iou:.2f}{tag}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cells.append(cv2.resize(ov, (640, 360)))
    while len(cells) % 2:
        cells.append(np.zeros((360, 640, 3), np.uint8))
    rows_img = [np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)]
    grid = np.vstack(rows_img)
    cv2.imwrite(str(OUT / "grid.jpg"), grid)
    print(f"saved: {OUT / 'grid.jpg'}")

    tmp_f.unlink(missing_ok=True)
    tmp_b.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
