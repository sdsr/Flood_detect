from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "datasets"


def overlay(img_path: Path, lbl_path: Path, want: str, color):
    im = cv2.imread(str(img_path))
    if im is None:
        return None
    h, w = im.shape[:2]
    n = 0
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if not p or p[0] != want:
            continue
        coords = [float(x) for x in p[1:]]
        if len(coords) == 4:
            cx, cy, bw, bh = coords
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)
            n += 1
        elif len(coords) >= 6:
            pts = np.array([[int(coords[i] * w), int(coords[i + 1] * h)] for i in range(0, len(coords) - 1, 2)], np.int32)
            if len(pts) >= 3:
                ov = im.copy()
                cv2.fillPoly(ov, [pts], color)
                cv2.addWeighted(ov, 0.4, im, 0.6, 0, im)
                cv2.polylines(im, [pts], True, color, 2, cv2.LINE_AA)
                n += 1
    return im, n


def pick(img_dir: Path, lbl_dir: Path, want: str, k: int):
    out = []
    if not lbl_dir.exists():
        return out
    for lbl in sorted(lbl_dir.glob("*.txt")):
        txt = lbl.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt or not any(ln.split() and ln.split()[0] == want for ln in txt.splitlines()):
            continue
        img = None
        for ext in (".jpg", ".png", ".jpeg", ".JPG"):
            cand = img_dir / (lbl.stem + ext)
            if cand.exists():
                img = cand
                break
        if img is None:
            continue
        out.append((img, lbl))
        if len(out) >= k:
            break
    return out


def label_bar(image, text, color=(255, 255, 255)):
    barred = cv2.copyMakeBorder(image, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:46], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return barred


def make_row(samples, want, color, tag, width=320):
    panels = []
    for img, lbl in samples:
        res = overlay(img, lbl, want, color)
        if res is None:
            continue
        im, n = res
        im = cv2.resize(im, (width, int(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)
        panels.append(label_bar(im, f"{tag} {lbl.stem[:18]} x{n}", color))
    if not panels:
        return None
    hmin = min(p.shape[0] for p in panels)
    panels = [cv2.resize(p, (width, hmin)) for p in panels]
    sep = np.full((hmin, 4, 3), 60, np.uint8)
    row = panels[0]
    for p in panels[1:]:
        row = cv2.hconcat([row, sep, p])
    return row


def main() -> int:
    rows = []

    rb = DS / "roboflow_road_flood_water_v7" / "train"
    rb_samples = pick(rb / "images", rb / "labels", "0", 4)
    r1 = make_row(rb_samples, "0", (255, 150, 0), "roboflow puddle")
    if r1 is not None:
        rows.append(r1)
        print(f"roboflow puddle samples: {len(rb_samples)}", flush=True)

    hk = DS / "hakpa_harbor_lvm_12"
    hk_samples = pick(hk / "images", hk / "labels", "0", 4)
    r2 = make_row(hk_samples, "0", (80, 230, 80), "hakpa water")
    if r2 is not None:
        rows.append(r2)
        print(f"hakpa water samples: {len(hk_samples)}", flush=True)

    if not rows:
        raise SystemExit("no samples found")
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30)) for r in rows]
    out_path = ROOT / "outputs" / "zeroshot" / "water_label_samples.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.vconcat(rows))
    print(f"saved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
