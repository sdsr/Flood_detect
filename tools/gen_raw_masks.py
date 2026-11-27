from __future__ import annotations

import gc
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--mask-thr", type=float, default=0.25)
_ap.add_argument("--out", default="raw_masks")
_ap.add_argument("--max-area", type=float, default=0.85)
_A = _ap.parse_args()

IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
LBL = ROOT / "datasets" / "hakpa_sam3_pseudo" / "labels"
RAW = ROOT / "outputs" / "experiments" / _A.out
RAW.mkdir(parents=True, exist_ok=True)

PROMPTS = ["muddy water", "flood water"]
MASK_THR = _A.mask_thr
INST_THR = 0.1
MAX_AREA_FRAC = _A.max_area


def main() -> int:
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    pos = [p.stem for p in sorted(LBL.glob("*.txt")) if p.stat().st_size > 0]
    bg = [p.stem for p in sorted(LBL.glob("*.txt")) if p.stat().st_size == 0]
    sp = sorted(set(pos[i] for i in np.linspace(0, len(pos) - 1, 10).astype(int)))
    sb = sorted(set(bg[i] for i in np.linspace(0, len(bg) - 1, 10).astype(int)))
    targets = [("water", n) for n in sp] + [("nowater", n) for n in sb]
    todo = [(g, n) for g, n in targets if not (RAW / f"{g}__{n}.npy").exists()]
    print(f"total={len(targets)} done={len(targets) - len(todo)} todo={len(todo)}", flush=True)
    if not todo:
        print("ALL DONE", flush=True)
        return 0

    print("loading SAM3 ...", flush=True)
    model = Sam3Model.from_pretrained("facebook/sam3").to("cpu")
    model.eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")

    for i, (g, n) in enumerate(todo):
        bgr = cv2.imread(str(IMG / f"{n}.jpg"))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w = bgr.shape[:2]
        u = np.zeros((h, w), bool)
        for text in PROMPTS:
            inp = proc(images=pil, text=text, return_tensors="pt")
            with torch.no_grad():
                o = model(**inp)
            res = proc.post_process_instance_segmentation(
                o, threshold=INST_THR, mask_threshold=MASK_THR,
                target_sizes=inp["original_sizes"].tolist())[0]
            pm = np.zeros((h, w), bool)
            for mm in res.get("masks", []):
                b = np.asarray(mm.cpu().numpy()).astype(bool)
                if b.shape != (h, w):
                    b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                pm |= b
            if float(pm.mean()) <= MAX_AREA_FRAC:
                u |= pm
            del o, res, inp
        np.save(RAW / f"{g}__{n}.npy", u)
        print(f"{i + 1}/{len(todo)} {g} {n} area={u.mean() * 100:.1f}%", flush=True)
        del bgr, pil, u
        gc.collect()

    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
