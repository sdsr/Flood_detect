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

VAL = ROOT / "datasets" / "yeongildae_manual_5s_labeled30_bg30" / "val"
FRAMES = [
    "yeongildae_00024_00121000ms",
    "yeongildae_00064_00321000ms",
    "yeongildae_00176_00881000ms",
]
GT_COLOR = (80, 230, 80)
PRED_COLOR = (200, 90, 255)
DEFAULT_PROMPTS = [
    "muddy water",
    "flooded road",
    "flood water",
    "water on the road",
    "muddy flood water",
]


def draw_gt(image, label_path: Path) -> int:
    if not label_path.exists():
        return 0
    h, w = image.shape[:2]
    polys = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        p = raw.split()
        if len(p) < 7 or p[0] != "1":
            continue
        c = [float(v) for v in p[1:]]
        pts = np.array([[int(c[i] * w), int(c[i + 1] * h)] for i in range(0, len(c) - 1, 2)], np.int32)
        if len(pts) >= 3:
            polys.append(pts)
    if polys:
        ov = image.copy()
        for pts in polys:
            cv2.fillPoly(ov, [pts], GT_COLOR)
        cv2.addWeighted(ov, 0.35, image, 0.65, 0, image)
        for pts in polys:
            cv2.polylines(image, [pts], True, GT_COLOR, 2, cv2.LINE_AA)
    return len(polys)


def overlay_masks(image, masks, color, alpha=0.45) -> int:
    n = 0
    for m in masks:
        b = np.asarray(m).astype(bool)
        if b.ndim != 2 or b.sum() == 0:
            continue
        col = image.copy()
        col[b] = color
        cv2.addWeighted(col, alpha, image, 1 - alpha, 0, image)
        cnts, _ = cv2.findContours((b * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, cnts, -1, color, 2, cv2.LINE_AA)
        n += 1
    return n


def label_bar(image, text, color=(255, 255, 255)):
    barred = cv2.copyMakeBorder(image, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:52], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return barred


def resize_w(image, width):
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sweep SAM3 text prompts at a fixed threshold.")
    ap.add_argument("--prompts", default="|".join(DEFAULT_PROMPTS), help="prompts separated by | ")
    ap.add_argument("--model", default="facebook/sam3")
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--panel-width", type=int, default=320)
    ap.add_argument("--out", default="outputs/zeroshot/sam3_prompt_sweep.jpg")
    args = ap.parse_args()

    prompts = [p.strip() for p in args.prompts.split("|") if p.strip()]

    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.model} on {dev} ...", flush=True)
    t0 = time.time()
    model = Sam3Model.from_pretrained(args.model).to(dev)
    model.eval()
    proc = Sam3Processor.from_pretrained(args.model)
    print(f"loaded in {time.time() - t0:.1f}s; threshold={args.threshold}", flush=True)

    rows = []
    for stem in FRAMES:
        im = cv2.imread(str(VAL / "images" / f"{stem}.jpg"))
        if im is None:
            print(f"skip {stem}", file=sys.stderr)
            continue
        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))

        gt_panel = im.copy()
        ngt = draw_gt(gt_panel, VAL / "labels" / f"{stem}.txt")
        panels = [label_bar(resize_w(gt_panel, args.panel_width), f"{stem[-9:]} GT x{ngt}", GT_COLOR)]

        line = [stem[-9:]]
        for prompt in prompts:
            inp = proc(images=pil, text=prompt, return_tensors="pt").to(dev)
            t1 = time.time()
            with torch.no_grad():
                out = model(**inp)
            sizes = inp.get("original_sizes").tolist()
            res = proc.post_process_instance_segmentation(
                out, threshold=args.threshold, mask_threshold=args.mask_threshold, target_sizes=sizes
            )[0]
            masks = res.get("masks", [])
            scores = res.get("scores", [])
            p = im.copy()
            n = overlay_masks(p, [m.cpu().numpy() for m in masks], PRED_COLOR)
            top = float(max(scores)) if len(scores) else 0.0
            panels.append(label_bar(resize_w(p, args.panel_width), f"{prompt[:18]} x{n} {top:.2f}", PRED_COLOR))
            line.append(f"[{prompt}]={n}({top:.2f}) {time.time() - t1:.0f}s")
        h0 = panels[0].shape[0]
        sep = np.full((h0, 4, 3), 60, np.uint8)
        row = panels[0]
        for pp in panels[1:]:
            row = cv2.hconcat([row, sep, pp])
        rows.append(row)
        print(" | ".join(line), flush=True)

    if not rows:
        raise SystemExit("no frames")
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.vconcat(rows))
    print(f"saved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
