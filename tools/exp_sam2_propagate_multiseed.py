"""실험 A-2: SAM2 멀티시드 전파. 라벨 프레임 k장 간격을 시드로, 시드 사이 구간만 전파.

단일 시드(전체 역전파, IoU 0.101)의 실패 원인이 '장기 전파 중 침수 면적 변화'였으므로,
시드를 촘촘히 두고 짧은 윈도우만 전파해 수동 라벨과의 IoU가 얼마나 회복되는지 측정한다.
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

from tools.exp_sam2_propagate import (  # noqa: E402
    collect_frames, gt_mask, seed_points, write_video, run_pass, to_full,
    GT_COLOR, PRED_COLOR,
)

OUT = ROOT / "outputs" / "experiments" / "20_sam2_multiseed"
SEED_STEP = 4


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = collect_frames()
    first = cv2.imread(str(frames[0][1]))
    H, W = first.shape[:2]
    gts = {img.stem: gt_mask(lbl, H, W) for _, img, lbl in frames}

    seed_idxs = list(range(0, len(frames), SEED_STEP))
    if seed_idxs[-1] != len(frames) - 1:
        seed_idxs.append(len(frames) - 1)
    print(f"frames={len(frames)} seeds={len(seed_idxs)} at {seed_idxs}")

    preds = {}
    for si, s in enumerate(seed_idxs):
        e = seed_idxs[si + 1] if si + 1 < len(seed_idxs) else len(frames) - 1
        window = frames[s:e + 1]
        if len(window) < 2 and s != len(frames) - 1:
            continue
        stem = window[0][1].stem
        pts = seed_points(gts[stem])
        if not pts:
            print(f"  seed {stem}: no GT component, skip")
            continue
        seg = OUT / f"_seg_{si}.mp4"
        write_video(window, seg, (W, H))
        print(f"  pass {si + 1}/{len(seed_idxs)}: {stem} -> {window[-1][1].stem} ({len(window)}f, pts={len(pts)})", flush=True)
        masks = run_pass(seg, pts, [1] * len(pts), 1024)
        for (_, img, _), m in zip(window, masks):
            if img.stem not in preds:  # 앞 윈도우 결과 우선
                preds[img.stem] = to_full(m, H, W)
        seg.unlink(missing_ok=True)

    rows = []
    seed_stems = {frames[i][1].stem for i in seed_idxs}
    for _, img, _ in frames:
        st = img.stem
        g = gts[st].astype(bool)
        p = preds.get(st, np.zeros((H, W), bool))
        union = (g | p).sum()
        iou = (g & p).sum() / union if union else 1.0
        rows.append((st, st in seed_stems, g.mean() * 100, p.mean() * 100, iou))

    non_seed = [r[4] for r in rows if not r[1]]
    all_iou = [r[4] for r in rows]
    print(f"mean IoU (non-seed n={len(non_seed)}) = {np.mean(non_seed):.3f}")
    print(f"mean IoU (all n={len(all_iou)})      = {np.mean(all_iou):.3f}")

    with open(OUT / "iou.csv", "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["stem", "is_seed", "gt_area_pct", "pred_area_pct", "iou"])
        for r in rows:
            wcsv.writerow([r[0], int(r[1]), f"{r[2]:.2f}", f"{r[3]:.2f}", f"{r[4]:.4f}"])
        wcsv.writerow(["MEAN_NONSEED", "", "", "", f"{np.mean(non_seed):.4f}"])

    sel = [i for i, r in enumerate(rows) if not r[1]]
    sel = np.array(sel)[np.linspace(0, len(sel) - 1, min(10, len(sel))).astype(int)]
    cells = []
    for i in sel:
        _, img_path, _ = frames[i]
        st = img_path.stem
        im = cv2.imread(str(img_path))
        p = preds.get(st, np.zeros((H, W), bool))
        ov = im.copy()
        ov[p] = (0.5 * np.array(PRED_COLOR) + 0.5 * ov[p]).astype(np.uint8)
        cnts, _ = cv2.findContours(gts[st], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, GT_COLOR, 3)
        cv2.rectangle(ov, (0, 0), (ov.shape[1], 44), (0, 0, 0), -1)
        cv2.putText(ov, f"{st[-16:]}  IoU={rows[i][4]:.2f}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cells.append(cv2.resize(ov, (640, 360)))
    while len(cells) % 2:
        cells.append(np.zeros((360, 640, 3), np.uint8))
    grid = np.vstack([np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)])
    cv2.imwrite(str(OUT / "grid.jpg"), grid)
    print(f"saved: {OUT / 'grid.jpg'}")


if __name__ == "__main__":
    main()
