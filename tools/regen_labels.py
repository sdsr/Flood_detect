from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_pseudo_dataset import mask_to_polygons, draw_overlay  # noqa: E402

ap = argparse.ArgumentParser(description="Regenerate YOLO-seg labels on existing frames with tuned SAM3 settings.")
ap.add_argument("--src", default="datasets/hakpa_sam3_pseudo/images")
ap.add_argument("--out", default="datasets/hakpa_sam3_v2")
ap.add_argument("--prompts", nargs="+", default=["muddy water", "flood water"])
ap.add_argument("--mask-thr", type=float, default=0.12)
ap.add_argument("--inst-thr", type=float, default=0.1)
ap.add_argument("--max-area", type=float, default=0.95)
ap.add_argument("--dilate", type=int, default=11)
ap.add_argument("--close", type=int, default=21)
ap.add_argument("--open-k", type=int, default=0)
ap.add_argument("--min-area-frac", type=float, default=0.003)
A = ap.parse_args()

SRC = ROOT / A.src
OUT = ROOT / A.out
OIMG = OUT / "images"
OLBL = OUT / "labels"
OOV = OUT / "overlays"
for d in (OIMG, OLBL, OOV):
    d.mkdir(parents=True, exist_ok=True)
(OUT / "data.yaml").write_text(
    f"path: {OUT.as_posix()}\ntrain: images\nval: images\nnames:\n  0: muddy_water\n",
    encoding="utf-8",
)


def smooth_mask(mask, open_k=0, dilate=11, close=21, blur=15):
    m = (np.asarray(mask).astype(np.uint8)) * 255
    if open_k > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    if dilate > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)))
    if close > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    if blur > 0:
        b = blur | 1
        m = cv2.GaussianBlur(m, (b, b), 0)
        m = (m > 127).astype(np.uint8) * 255
    return m > 0


def main() -> int:
    imgs = sorted(SRC.glob("*.jpg"))
    if not imgs:
        print(f"no images in {SRC}", flush=True)
        return 1
    todo = [p for p in imgs if not (OLBL / f"{p.stem}.txt").exists()]
    print(f"total={len(imgs)} done={len(imgs) - len(todo)} todo={len(todo)} "
          f"prompts={A.prompts} mask_thr={A.mask_thr} max_area={A.max_area} dilate={A.dilate}", flush=True)
    if not todo:
        print("ALL DONE", flush=True)
        return 0

    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    print("loading SAM3 ...", flush=True)
    model = Sam3Model.from_pretrained("facebook/sam3").to("cpu")
    model.eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")

    meta_f = open(OUT / "meta.jsonl", "a", encoding="utf-8")
    done = n_pos = n_bg = 0
    t_start = time.time()
    for k, imgp in enumerate(todo):
        name = imgp.stem
        dst = OIMG / imgp.name
        if not dst.exists():
            shutil.copy2(imgp, dst)
        bgr = cv2.imread(str(imgp))
        if bgr is None:
            print(f"  {name} imread FAIL", flush=True)
            continue
        h, w = bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        union = np.zeros((h, w), bool)
        for text in A.prompts:
            inp = proc(images=pil, text=text, return_tensors="pt")
            with torch.no_grad():
                o = model(**inp)
            res = proc.post_process_instance_segmentation(
                o, threshold=A.inst_thr, mask_threshold=A.mask_thr,
                target_sizes=inp["original_sizes"].tolist())[0]
            pm = np.zeros((h, w), bool)
            for mm in res.get("masks", []):
                b = np.asarray(mm.cpu().numpy()).astype(bool)
                if b.shape != (h, w):
                    b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                pm |= b
            if float(pm.mean()) <= A.max_area:
                union |= pm
            del o, res, inp

        sm = smooth_mask(union, open_k=A.open_k, dilate=A.dilate, close=A.close) if union.any() else union
        polys = mask_to_polygons(sm, w, h, A.min_area_frac, close_ksize=0) if sm.any() else []

        with open(OLBL / f"{name}.txt", "w", encoding="utf-8") as lf:
            for p in polys:
                coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in p)
                lf.write(f"0 {coords}\n")
        ov = draw_overlay(bgr, polys, f"{name} n={len(polys)} area={float(sm.mean()) * 100:.0f}%")
        cv2.imwrite(str(OOV / f"{name}.jpg"), ov)
        meta_f.write(json.dumps({"name": name, "n": len(polys),
                                 "kind": "pos" if polys else "bg"}, ensure_ascii=False) + "\n")
        meta_f.flush()

        if polys:
            n_pos += 1
        else:
            n_bg += 1
        done += 1
        if done <= 3 or done % 20 == 0:
            elapsed = time.time() - t_start
            rate = elapsed / max(done, 1)
            remain = rate * (len(todo) - k - 1)
            print(f"  [{k + 1}/{len(todo)}] {name} n={len(polys)} "
                  f"(pos={n_pos} bg={n_bg}) {rate:.1f}s/img ETA~{remain / 3600:.1f}h", flush=True)
        del bgr, pil, union, sm
        gc.collect()

    meta_f.close()
    print(f"ALL DONE processed={done} pos={n_pos} bg={n_bg}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
