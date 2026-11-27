from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MUDDY_COLOR = (200, 90, 255)


def mask_to_polygons(mask_bool, w, h, min_area_frac, eps_frac=0.0025, close_ksize=9):
    m = (np.asarray(mask_bool).astype(np.uint8)) * 255
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    if close_ksize > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_frac * w * h
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        eps = eps_frac * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True)
        if len(approx) < 3:
            continue
        pts = [
            (min(max(float(x) / w, 0.0), 1.0), min(max(float(y) / h, 0.0), 1.0))
            for [[x, y]] in approx
        ]
        polys.append(pts)
    return polys


def draw_overlay(bgr, polys, label):
    out = bgr.copy()
    h, w = out.shape[:2]
    if polys:
        overlay = out.copy()
        for p in polys:
            pts = np.array([[int(x * w), int(y * h)] for x, y in p], np.int32)
            cv2.fillPoly(overlay, [pts], MUDDY_COLOR)
        cv2.addWeighted(overlay, 0.4, out, 0.6, 0, out)
        for p in polys:
            pts = np.array([[int(x * w), int(y * h)] for x, y in p], np.int32)
            cv2.polylines(out, [pts], True, MUDDY_COLOR, 2, cv2.LINE_AA)
    color = (255, 255, 255) if polys else (120, 200, 120)
    bar = cv2.copyMakeBorder(out, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(bar, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    return bar


def extract_frames(video, interval_sec, images_dir, max_seconds, start_sec=0):
    """Use ffmpeg fps filter for robust, timestamp-accurate sampling (no random seek)."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tag = Path(video).stem
    marker = images_dir / f".{tag}.extracted"
    if marker.exists():
        existing = sorted(images_dir.glob(f"{tag}_*.jpg"))
        print(f"{tag}: {len(existing)} frames already extracted (marker), skip", flush=True)
        return existing
    out_pattern = str(images_dir / f"{tag}_%05d.jpg")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if start_sec > 0:
        cmd += ["-ss", str(start_sec)]
    cmd += ["-i", str(video)]
    if max_seconds > 0:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-vf", f"fps=1/{interval_sec}", "-q:v", "2",
            "-start_number", "0", out_pattern, "-y"]
    print(f"{tag}: extracting (interval={interval_sec}s) ...", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    res = sorted(images_dir.glob(f"{tag}_*.jpg"))
    marker.write_text(str(len(res)), encoding="utf-8")
    print(f"{tag}: extracted {len(res)} frames in {time.time() - t0:.1f}s", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Build YOLO-seg pseudo-label dataset from videos via ffmpeg sampling + SAM3.")
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--interval-sec", type=float, default=5.0)
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--text", default="muddy water")
    ap.add_argument("--model", default="facebook/sam3")
    ap.add_argument("--min-area-frac", type=float, default=0.003)
    ap.add_argument("--out", default="datasets/hakpa_sam3_pseudo")
    ap.add_argument("--max-seconds", type=int, default=0, help="0=full; >0 limit per video (smoke test)")
    ap.add_argument("--start-sec", type=int, default=0, help="ffmpeg -ss offset (smoke/positive test)")
    args = ap.parse_args()

    out = ROOT / args.out
    img_dir = out / "images"
    lbl_dir = out / "labels"
    ov_dir = out / "overlays"
    for d in (img_dir, lbl_dir, ov_dir):
        d.mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images\nval: images\nnames:\n  0: muddy_water\n",
        encoding="utf-8",
    )
    meta_path = out / "meta.jsonl"

    all_imgs = []
    for vp in args.videos:
        all_imgs.extend(extract_frames(vp, args.interval_sec, img_dir, args.max_seconds, args.start_sec))
    all_imgs = sorted(all_imgs)
    print(f"total frames available: {len(all_imgs)}", flush=True)
    if not all_imgs:
        raise SystemExit("no frames extracted")

    todo = [p for p in all_imgs if not (lbl_dir / f"{p.stem}.txt").exists()]
    print(f"to process: {len(todo)} (already labeled: {len(all_imgs) - len(todo)})", flush=True)
    if not todo:
        print("nothing to do; all frames already labeled", flush=True)
        return 0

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

    done = n_pos = n_bg = 0
    t_start = time.time()
    meta_f = open(meta_path, "a", encoding="utf-8")
    for k, imgp in enumerate(todo):
        name = imgp.stem
        tag, seq_s = name.rsplit("_", 1)
        try:
            seq = int(seq_s)
        except ValueError:
            seq = k
        ms = int(seq * args.interval_sec * 1000)
        bgr = cv2.imread(str(imgp))
        if bgr is None:
            print(f"  [{k + 1}/{len(todo)}] {name} imread FAIL", flush=True)
            continue
        h, w = bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        t1 = time.time()
        inp = proc(images=pil, text=args.text, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model(**inp)
        res = proc.post_process_instance_segmentation(
            o, threshold=args.thr, mask_threshold=args.mask_threshold,
            target_sizes=inp.get("original_sizes").tolist(),
        )[0]
        masks = res.get("masks", [])
        union = np.zeros((h, w), dtype=bool)
        for mm in masks:
            b = np.asarray(mm.cpu().numpy()).astype(bool)
            if b.shape != (h, w):
                b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            union |= b
        polys_all = mask_to_polygons(union, w, h, args.min_area_frac) if union.any() else []

        with open(lbl_dir / f"{name}.txt", "w", encoding="utf-8") as lf:
            for p in polys_all:
                coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in p)
                lf.write(f"0 {coords}\n")
        mm_ss = f"{ms // 60000:02d}:{(ms // 1000) % 60:02d}"
        ov = draw_overlay(bgr, polys_all, f"{name} t={mm_ss} n={len(polys_all)}")
        cv2.imwrite(str(ov_dir / f"{name}.jpg"), ov)
        rec = {"name": name, "video": tag, "seq": seq, "ms": ms,
               "n": len(polys_all), "kind": "pos" if polys_all else "bg"}
        meta_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        meta_f.flush()

        if polys_all:
            n_pos += 1
        else:
            n_bg += 1
        done += 1
        if done <= 3 or done % 10 == 0:
            elapsed = time.time() - t_start
            rate = elapsed / max(done, 1)
            remain = rate * (len(todo) - k - 1)
            print(
                f"  [{k + 1}/{len(todo)}] {name} n={len(polys_all)} {time.time() - t1:.1f}s "
                f"(pos={n_pos} bg={n_bg}) ETA~{remain / 3600:.1f}h",
                flush=True,
            )
    meta_f.close()
    print(f"DONE processed={done} pos={n_pos} bg={n_bg} total_labeled={len(all_imgs)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
