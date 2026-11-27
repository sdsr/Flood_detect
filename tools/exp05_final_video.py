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
BEFORE_COLOR = (60, 60, 235)   # red-ish (before, over-detect prone)
AFTER_COLOR = (0, 200, 120)    # green (after, cleaner)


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
    ap = argparse.ArgumentParser(description="Exp05: before/after video of inference-setting optimization.")
    ap.add_argument("--model", default="models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt")
    ap.add_argument("--before-imgsz", type=int, default=512)
    ap.add_argument("--before-conf", type=float, default=0.25)
    ap.add_argument("--after-imgsz", type=int, default=640)
    ap.add_argument("--after-conf", type=float, default=0.45)
    ap.add_argument("--class-id", type=int, default=1)
    ap.add_argument("--num-frames", type=int, default=20)
    ap.add_argument("--panel-width", type=int, default=460)
    ap.add_argument("--hold-sec", type=float, default=1.5)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--frames-dir", default=str(SEEK))
    ap.add_argument("--outdir", default="outputs/experiments/05_final_video")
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

    det = YOLO(str(ROOT / args.model))

    before, after = {}, {}
    t0 = time.time()
    for s, im in frames:
        rb = det.predict(im, conf=args.before_conf, imgsz=args.before_imgsz, classes=[args.class_id], verbose=False)[0]
        ra = det.predict(im, conf=args.after_conf, imgsz=args.after_imgsz, classes=[args.class_id], verbose=False)[0]
        before[s] = list(rb.masks.xy) if rb.masks is not None else []
        after[s] = list(ra.masks.xy) if ra.masks is not None else []
    print(f"inference done in {time.time() - t0:.1f}s", flush=True)

    pw = args.panel_width

    def compose(s, im):
        p_in = im.copy()
        p_b = im.copy()
        nb = draw_polys(p_b, before[s], BEFORE_COLOR)
        p_a = im.copy()
        na = draw_polys(p_a, after[s], AFTER_COLOR)
        bars = [
            label_bar(resize_w(p_in, pw), f"INPUT {ts_label(s)}"),
            label_bar(resize_w(p_b, pw), f"BEFORE 512/conf.25 x{nb}", BEFORE_COLOR),
            label_bar(resize_w(p_a, pw), f"AFTER 640/conf.45 x{na}", AFTER_COLOR),
        ]
        h0 = bars[0].shape[0]
        sep = np.full((h0, 4, 3), 60, dtype=np.uint8)
        row = bars[0]
        for b in bars[1:]:
            row = cv2.hconcat([row, sep, b])
        return row

    first = compose(*frames[0])
    H, W = first.shape[:2]
    out_path = outdir / "before_after_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (W, H))
    hold = max(1, int(args.hold_sec * args.fps))
    for i, (s, im) in enumerate(frames):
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
