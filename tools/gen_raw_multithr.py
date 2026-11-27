from __future__ import annotations

import gc
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMG = ROOT / "datasets" / "hakpa_sam3_pseudo" / "images"
LBL = ROOT / "datasets" / "hakpa_sam3_pseudo" / "labels"
RAW = ROOT / "outputs" / "experiments" / "raw50"
RAW.mkdir(parents=True, exist_ok=True)

PROMPTS = ["muddy water", "flood water"]
THRS = [0.25, 0.30, 0.40, 0.50]
INST_THR = 0.1
MAX_AREA_FRAC = 0.95
N_POS = 35
N_BG = 15


def done(g, n):
    return all((RAW / f"{t}__{g}__{n}.npy").exists() for t in THRS)


def main() -> int:
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    pos = [p.stem for p in sorted(LBL.glob("*.txt")) if p.stat().st_size > 0]
    bg = [p.stem for p in sorted(LBL.glob("*.txt")) if p.stat().st_size == 0]
    sp = sorted(set(pos[i] for i in np.linspace(0, len(pos) - 1, N_POS).astype(int)))
    sb = sorted(set(bg[i] for i in np.linspace(0, len(bg) - 1, N_BG).astype(int)))
    targets = [("water", n) for n in sp] + [("nowater", n) for n in sb]
    todo = [(g, n) for g, n in targets if not done(g, n)]
    print(f"total={len(targets)} done={len(targets) - len(todo)} todo={len(todo)} thrs={THRS}", flush=True)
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
        outs = []
        for text in PROMPTS:
            inp = proc(images=pil, text=text, return_tensors="pt")
            with torch.no_grad():
                o = model(**inp)
            outs.append((o, inp))
        for thr in THRS:
            union = np.zeros((h, w), bool)
            for o, inp in outs:
                res = proc.post_process_instance_segmentation(
                    o, threshold=INST_THR, mask_threshold=thr,
                    target_sizes=inp["original_sizes"].tolist())[0]
                pm = np.zeros((h, w), bool)
                for mm in res.get("masks", []):
                    b = np.asarray(mm.cpu().numpy()).astype(bool)
                    if b.shape != (h, w):
                        b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    pm |= b
                if float(pm.mean()) <= MAX_AREA_FRAC:
                    union |= pm
            np.save(RAW / f"{thr}__{g}__{n}.npy", union)
        areas = {t: round(float(np.load(RAW / f"{t}__{g}__{n}.npy").mean()) * 100, 1) for t in THRS}
        print(f"{i + 1}/{len(todo)} {g} {n} areas={areas}", flush=True)
        del outs
        gc.collect()

    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
