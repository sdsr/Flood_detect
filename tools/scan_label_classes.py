from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "datasets"


def scan_split(split_dir: Path):
    cls = Counter()
    lbls = 0
    empty = 0
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    if not lbl_dir.exists():
        return None
    imgs = sum(1 for _ in img_dir.glob("*.*")) if img_dir.exists() else 0
    for lbl in lbl_dir.glob("*.txt"):
        lbls += 1
        txt = lbl.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            empty += 1
            continue
        for line in txt.splitlines():
            p = line.split()
            if p:
                cls[p[0]] += 1
    return imgs, lbls, empty, cls


def main() -> int:
    if not DS.exists():
        raise SystemExit(f"no datasets dir: {DS}")
    print(f"{'dataset/split':<58} {'imgs':>5} {'lbls':>5} {'empty':>5} {'water(0)':>9} {'muddy(1)':>9} other", flush=True)
    print("-" * 110, flush=True)
    for ds in sorted([d for d in DS.iterdir() if d.is_dir()]):
        # dataset may have splits (train/val/test) or be flat (images/labels)
        split_candidates = []
        for split in ("train", "val", "valid", "test"):
            if (ds / split / "labels").exists():
                split_candidates.append(ds / split)
        if (ds / "labels").exists():
            split_candidates.append(ds)
        if not split_candidates:
            continue
        for sp in split_candidates:
            res = scan_split(sp)
            if res is None:
                continue
            imgs, lbls, empty, cls = res
            c0 = cls.get("0", 0)
            c1 = cls.get("1", 0)
            other = {k: v for k, v in cls.items() if k not in ("0", "1")}
            rel = sp.relative_to(DS).as_posix()
            print(f"{rel:<58} {imgs:>5} {lbls:>5} {empty:>5} {c0:>9} {c1:>9} {other if other else ''}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
