from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEK = ROOT / "datasets" / "yeongildae_seekable_5s" / "images"
PRED_COLOR = (200, 90, 255)


def overlay_masks(image, masks, color, alpha=0.45):
    h, w = image.shape[:2]
    n = 0
    for m in masks:
        b = np.asarray(m).astype(bool)
        if b.ndim != 2 or b.sum() == 0:
            continue
        if b.shape != (h, w):
            b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        col = image.copy()
        col[b] = color
        cv2.addWeighted(col, alpha, image, 1 - alpha, 0, image)
        cnts, _ = cv2.findContours((b * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, cnts, -1, color, 2, cv2.LINE_AA)
        n += 1
    return n


def label_bar(image, text, color=(255, 255, 255)):
    barred = cv2.copyMakeBorder(image, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:40], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return barred


def resize_w(image, width):
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def ts_label(stem: str) -> str:
    try:
        last = stem.split("_")[-1]
        if last.endswith("ms"):
            s = int(last.replace("ms", "")) // 1000
        else:
            s = int(last) * 5  # hakpa frames sampled at 5s interval
        return f"{s // 60:02d}:{s % 60:02d}"
    except Exception:
        return stem[-9:]


def load_frames(args, thrs):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"cannot open video: {args.video}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0:
            fps = 30.0
        n = min(args.num_frames, total) if total > 0 else args.num_frames
        idxs = np.linspace(0, max(total - 1, 0), n).astype(int)
        print(f"extracting {n} frames from video total={total} fps={fps:.1f} ...", flush=True)
        frames = []
        for j, idx in enumerate(idxs):
            t_ex = time.time()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, im = cap.read()
            if ok and im is not None:
                ms = int(idx / fps * 1000)
                frames.append((f"v_{int(idx):06d}_{ms:08d}ms", im))
            print(f"  extract {j + 1}/{n} idx={idx} ok={ok} {time.time() - t_ex:.2f}s", flush=True)
        cap.release()
        print(f"selected {len(frames)} frames from video (thresholds={thrs})", flush=True)
    else:
        frames_dir = Path(args.frames_dir)
        all_imgs = sorted(frames_dir.glob(args.pattern))
        if not all_imgs:
            raise SystemExit(f"no frames in {frames_dir} matching {args.pattern}")
        n = min(args.num_frames, len(all_imgs))
        idxs = np.linspace(0, len(all_imgs) - 1, n).astype(int)
        selected = [all_imgs[i] for i in idxs]
        frames = [(p.stem, cv2.imread(str(p))) for p in selected]
        frames = [(s, im) for s, im in frames if im is not None]
        print(f"selected {len(frames)} frames from {len(all_imgs)} (thresholds={thrs})", flush=True)
    if not frames:
        raise SystemExit("no frames loaded")
    return frames


def compose(im, thr_masks, thrs, pw, stem):
    bars = [label_bar(resize_w(im.copy(), pw), f"INPUT {ts_label(stem)}")]
    for thr in thrs:
        p = im.copy()
        nn = overlay_masks(p, thr_masks.get(thr, []), PRED_COLOR)
        bars.append(label_bar(resize_w(p, pw), f"thr {thr}  x{nn}", PRED_COLOR))
    h0 = bars[0].shape[0]
    sep = np.full((h0, 4, 3), 60, np.uint8)
    row = bars[0]
    for b in bars[1:]:
        row = cv2.hconcat([row, sep, b])
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="SAM3 score-threshold sweep as a single grid video (memory-safe, cached panels).")
    ap.add_argument("--text", default="muddy water")
    ap.add_argument("--model", default="facebook/sam3")
    ap.add_argument("--thresholds", default="0.5,0.4,0.3,0.2,0.1")
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--num-frames", type=int, default=12)
    ap.add_argument("--panel-width", type=int, default=300)
    ap.add_argument("--hold-sec", type=float, default=1.2)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--frames-dir", default=str(SEEK))
    ap.add_argument("--pattern", default="*.jpg", help="Glob pattern within frames-dir (e.g. hakpa_ch01_*.jpg).")
    ap.add_argument("--video", default=None, help="Optional video file path; overrides --frames-dir.")
    ap.add_argument("--outdir", default="outputs/experiments/09_sam3_threshold_video")
    args = ap.parse_args()

    thrs = [float(t) for t in args.thresholds.split(",") if t.strip()]
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    frames = load_frames(args, thrs)
    pw = args.panel_width

    cache_path = outdir / "panels_cache.pkl"
    panels = None
    if cache_path.exists():
        try:
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            if len(cached) == len(frames):
                panels = cached
                print(f"loaded panel cache: {cache_path} ({len(panels)} panels)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"cache load failed: {exc}", flush=True)

    if panels is None:
        import torch
        from PIL import Image
        from transformers import Sam3Model, Sam3Processor

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"loading {args.model} on {dev} ...", flush=True)
        t0 = time.time()
        model = Sam3Model.from_pretrained(args.model).to(dev)
        model.eval()
        proc = Sam3Processor.from_pretrained(args.model)
        print(f"loaded in {time.time() - t0:.1f}s", flush=True)

        panels = []
        for i, (stem, im) in enumerate(frames):
            pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            inp = proc(images=pil, text=args.text, return_tensors="pt").to(dev)
            t1 = time.time()
            with torch.no_grad():
                out = model(**inp)
            sizes = inp.get("original_sizes").tolist()
            thr_masks = {}
            counts = []
            for thr in thrs:
                res = proc.post_process_instance_segmentation(
                    out, threshold=thr, mask_threshold=args.mask_threshold, target_sizes=sizes
                )[0]
                thr_masks[thr] = [m.cpu().numpy() for m in res.get("masks", [])]
                counts.append(f"{thr}:{len(thr_masks[thr])}")
            panels.append(compose(im, thr_masks, thrs, pw, stem))
            del out, thr_masks
            print(f"  frame {i + 1}/{len(frames)} {ts_label(stem)} infer={time.time() - t1:.1f}s  " + " ".join(counts), flush=True)
        try:
            with open(cache_path, "wb") as f:
                pickle.dump(panels, f)
            print(f"saved panel cache: {cache_path}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"cache save failed: {exc}", flush=True)

    panel_dir = outdir / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    for i, panel in enumerate(panels):
        ts = ts_label(frames[i][0]) if i < len(frames) else f"{i:02d}"
        cv2.imwrite(str(panel_dir / f"panel_{i:02d}_{ts.replace(':', 'm')}.jpg"), panel)
    print(f"saved {len(panels)} panels to {panel_dir}", flush=True)

    H, W = panels[0].shape[:2]
    out_path = outdir / "sam3_threshold_sweep.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (W, H))
    hold = max(1, int(args.hold_sec * args.fps))
    for panel in panels:
        if panel.shape[:2] != (H, W):
            panel = cv2.resize(panel, (W, H))
        for _ in range(hold):
            vw.write(panel)
    vw.release()
    print(f"saved: {out_path} ({W}x{H}, {len(panels)} scenes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
