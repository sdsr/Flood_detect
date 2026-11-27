from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEK = ROOT / "datasets" / "yeongildae_seekable_5s" / "images"
OUR_COLOR = (0, 170, 255)
SAM3_COLOR = (200, 90, 255)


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


def overlay_masks(image, masks, color, alpha=0.45):
    count = 0
    for mask in masks:
        b = np.asarray(mask).astype(bool)
        if b.ndim != 2 or b.sum() == 0:
            continue
        colored = image.copy()
        colored[b] = color
        cv2.addWeighted(colored, alpha, image, 1 - alpha, 0, image)
        cnts, _ = cv2.findContours((b * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, cnts, -1, color, 2, cv2.LINE_AA)
        count += 1
    return count


def label_bar(image, text, color=(255, 255, 255)):
    barred = cv2.copyMakeBorder(image, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:60], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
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
    ap = argparse.ArgumentParser(description="Build a video showing our yolo11n + SAM3 complementary (ensemble) muddy-water detection.")
    ap.add_argument("--our-model", default="models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt")
    ap.add_argument("--sam3-model", default="facebook/sam3")
    ap.add_argument("--sam3-text", default="muddy water")
    ap.add_argument("--sam3-threshold", type=float, default=0.2)
    ap.add_argument("--our-conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--class-id", type=int, default=1)
    ap.add_argument("--num-frames", type=int, default=20)
    ap.add_argument("--panel-width", type=int, default=440)
    ap.add_argument("--hold-sec", type=float, default=1.5)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--skip-sam3", action="store_true")
    ap.add_argument("--frames-dir", default=str(SEEK))
    ap.add_argument("--out", default="outputs/zeroshot/our_sam3_ensemble_video.mp4")
    args = ap.parse_args()

    frames_dir = Path(args.frames_dir)
    all_imgs = sorted(frames_dir.glob("*.jpg"))
    if not all_imgs:
        raise SystemExit(f"no frames in {frames_dir}")
    n = min(args.num_frames, len(all_imgs))
    idxs = np.linspace(0, len(all_imgs) - 1, n).astype(int)
    selected = [all_imgs[i] for i in idxs]
    frames = [(p.stem, cv2.imread(str(p))) for p in selected]
    frames = [(s, im) for s, im in frames if im is not None]
    print(f"selected {len(frames)} frames from {len(all_imgs)}", flush=True)

    keys = [s for s, _ in frames]
    our_polys = {k: [] for k in keys}
    sam3_masks = {k: [] for k in keys}

    from ultralytics import YOLO

    print("[1/2] our yolo11n ...", flush=True)
    t0 = time.time()
    det = YOLO(str(ROOT / args.our_model))
    for s, im in frames:
        r = det.predict(im, conf=args.our_conf, imgsz=args.imgsz, classes=[args.class_id], verbose=False)[0]
        our_polys[s] = list(r.masks.xy) if r.masks is not None else []
    del det
    gc.collect()
    print(f"  done in {time.time() - t0:.1f}s", flush=True)

    sam3_status = "skipped"
    if not args.skip_sam3:
        try:
            import torch
            from PIL import Image
            from transformers import Sam3Model, Sam3Processor

            print("[2/2] SAM3 ...", flush=True)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            t0 = time.time()
            m = Sam3Model.from_pretrained(args.sam3_model).to(dev)
            m.eval()
            sp = Sam3Processor.from_pretrained(args.sam3_model)
            print(f"  SAM3 loaded in {time.time() - t0:.1f}s (threshold={args.sam3_threshold})", flush=True)
            for i, (s, im) in enumerate(frames):
                pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                inp = sp(images=pil, text=args.sam3_text, return_tensors="pt").to(dev)
                with torch.no_grad():
                    out = m(**inp)
                res = sp.post_process_instance_segmentation(
                    out, threshold=args.sam3_threshold, mask_threshold=0.5, target_sizes=inp.get("original_sizes").tolist()
                )[0]
                sam3_masks[s] = [mm.cpu().numpy() for mm in res.get("masks", [])]
                if (i + 1) % 5 == 0:
                    print(f"  SAM3 {i + 1}/{len(frames)}", flush=True)
            del m
            gc.collect()
            sam3_status = "ok"
        except Exception as exc:  # noqa: BLE001
            sam3_status = f"unavailable({type(exc).__name__})"
            print(f"SAM3 failed: {exc}", file=sys.stderr)

    pw = args.panel_width

    def compose(s, im):
        p_in = im.copy()
        p_our = im.copy()
        n_our = draw_polys(p_our, our_polys[s], OUR_COLOR)
        p_s3 = im.copy()
        n_s3 = overlay_masks(p_s3, sam3_masks[s], SAM3_COLOR)
        p_cb = im.copy()
        draw_polys(p_cb, our_polys[s], OUR_COLOR)
        overlay_masks(p_cb, sam3_masks[s], SAM3_COLOR)
        s3lab = f"SAM3@{args.sam3_threshold} x{n_s3}" if sam3_status == "ok" else f"SAM3:{sam3_status}"
        bars = [
            label_bar(resize_w(p_in, pw), f"INPUT {ts_label(s)}"),
            label_bar(resize_w(p_our, pw), f"OUR yolo11n x{n_our}", OUR_COLOR),
            label_bar(resize_w(p_s3, pw), s3lab, SAM3_COLOR),
            label_bar(resize_w(p_cb, pw), f"COMBINED (OUR+SAM3)", (255, 255, 255)),
        ]
        h0 = bars[0].shape[0]
        sep = np.full((h0, 4, 3), 60, dtype=np.uint8)
        row = bars[0]
        for b in bars[1:]:
            row = cv2.hconcat([row, sep, b])
        return row

    first = compose(*frames[0])
    H, W = first.shape[:2]
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (W, H))
    hold = max(1, int(args.hold_sec * args.fps))
    for i, (s, im) in enumerate(frames):
        panel = compose(s, im)
        if panel.shape[:2] != (H, W):
            panel = cv2.resize(panel, (W, H))
        for _ in range(hold):
            vw.write(panel)
        print(f"render {i + 1}/{len(frames)} {ts_label(s)}", flush=True)
    vw.release()
    print(f"sam3_status: {sam3_status}", flush=True)
    print(f"saved: {out_path} ({W}x{H}, {len(frames)} scenes, {hold / args.fps:.1f}s each)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
