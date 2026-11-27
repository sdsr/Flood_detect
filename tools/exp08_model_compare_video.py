from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEK = ROOT / "datasets" / "yeongildae_seekable_5s" / "images"
OLD_COLOR = (60, 60, 235)    # red-ish (old)
NEW_COLOR = (0, 200, 120)    # green (new, adopted)


def draw_polys(image, polygons, color, alpha=0.4, thickness=2):
    valid = [np.asarray(p, dtype=np.int32) for p in polygons if len(np.asarray(p)) >= 3]
    if not valid:
        return 0
    overlay = image.copy()
    for pts in valid:
        cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    for pts in valid:
        cv2.polylines(image, [pts], True, color, thickness, cv2.LINE_AA)
    return len(valid)


def label_bar(image, text, color=(255, 255, 255)):
    barred = cv2.copyMakeBorder(image, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:48], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return barred


def resize_w(image, width):
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def ts_label(stem: str) -> str:
    try:
        ms = int(stem.split("_")[-1].replace("ms", ""))
        s = ms // 1000
        return f"{s // 60:02d}:{s % 60:02d}"
    except Exception:
        return stem[-10:]


def main() -> int:
    ap = argparse.ArgumentParser(description="Exp08: old vs new model comparison video.")
    ap.add_argument("--old-model", default="models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt")
    ap.add_argument("--old-conf", type=float, default=0.45)
    ap.add_argument("--old-imgsz", type=int, default=640)
    ap.add_argument("--new-model", default="models/flood_seg/yeongildae_muddy_640_std_e120_best.pt")
    ap.add_argument("--new-conf", type=float, default=0.25)
    ap.add_argument("--new-imgsz", type=int, default=640)
    ap.add_argument("--class-id", type=int, default=1)
    ap.add_argument("--num-frames", type=int, default=20)
    ap.add_argument("--panel-width", type=int, default=460)
    ap.add_argument("--hold-sec", type=float, default=1.5)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--frames-dir", default=str(SEEK))
    ap.add_argument("--outdir", default="outputs/experiments/08_old_new_video")
    args = ap.parse_args()

    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    frames_dir = Path(args.frames_dir)
    all_imgs = sorted(frames_dir.glob("*.jpg"))
    if not all_imgs:
        raise SystemExit(f"no frames in {frames_dir}")
    n = min(args.num_frames, len(all_imgs))
    idxs = np.linspace(0, len(all_imgs) - 1, n).astype(int)
    selected = [all_imgs[i] for i in idxs]
    frames = [(p.stem, cv2.imread(str(p))) for p in selected]
    frames = [(s, im) for s, im in frames if im is not None]
    print(f"selected {len(frames)} frames", flush=True)

    from ultralytics import YOLO

    old = YOLO(str(ROOT / args.old_model))
    new = YOLO(str(ROOT / args.new_model))

    old_polys, new_polys = {}, {}
    t0 = time.time()
    for s, im in frames:
        ro = old.predict(im, conf=args.old_conf, imgsz=args.old_imgsz, classes=[args.class_id], verbose=False)[0]
        rn = new.predict(im, conf=args.new_conf, imgsz=args.new_imgsz, classes=[args.class_id], verbose=False)[0]
        old_polys[s] = list(ro.masks.xy) if ro.masks is not None else []
        new_polys[s] = list(rn.masks.xy) if rn.masks is not None else []
    print(f"inference done in {time.time() - t0:.1f}s", flush=True)

    pw = args.panel_width

    def compose(s, im):
        p_in = im.copy()
        p_o = im.copy()
        no = draw_polys(p_o, old_polys[s], OLD_COLOR)
        p_n = im.copy()
        nn = draw_polys(p_n, new_polys[s], NEW_COLOR)
        bars = [
            label_bar(resize_w(p_in, pw), f"INPUT {ts_label(s)}"),
            label_bar(resize_w(p_o, pw), f"OLD aug_e120 c.45 x{no}", OLD_COLOR),
            label_bar(resize_w(p_n, pw), f"NEW std_e120 c.25 x{nn}", NEW_COLOR),
        ]
        h0 = bars[0].shape[0]
        sep = np.full((h0, 4, 3), 60, dtype=np.uint8)
        row = bars[0]
        for b in bars[1:]:
            row = cv2.hconcat([row, sep, b])
        return row

    first = compose(*frames[0])
    H, W = first.shape[:2]
    out_path = outdir / "old_new_compare.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (W, H))
    hold = max(1, int(args.hold_sec * args.fps))
    for s, im in frames:
        panel = compose(s, im)
        if panel.shape[:2] != (H, W):
            panel = cv2.resize(panel, (W, H))
        for _ in range(hold):
            vw.write(panel)
    vw.release()
    print(f"saved: {out_path} ({W}x{H}, {len(frames)} scenes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
