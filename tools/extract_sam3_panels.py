"""침수가 잡힌 대표 프레임의 SAM3 threshold sweep 패널을 모아 한 장으로 합친다."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "outputs" / "experiments"
OUT = EXP / "sam3_hakpa_flood_panels_n50.jpg"

# (채널, 폴더, 보여줄 패널 인덱스들) - 침수 검출이 강한 프레임 위주(0-base)
SEL = [
    ("ch01", "14_sam3_hakpa_ch01_n50", [10, 12]),
    ("ch02", "15_sam3_hakpa_ch02_n50", [10, 15]),
    ("ch03", "16_sam3_hakpa_ch03_n50", [8, 23]),
]


def label_row(panel, text):
    h = panel.shape[0]
    bar = np.zeros((h, 90, 3), np.uint8)
    cv2.putText(bar, text, (6, h // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([bar, panel])


def main():
    rows = []
    for ch, folder, idxs in SEL:
        pdir = EXP / folder / "panels"
        files = sorted(pdir.glob("panel_*.jpg"))
        if not files:
            print(f"missing panels: {pdir}")
            continue
        for i in idxs:
            if i < len(files):
                img = cv2.imread(str(files[i]))
                if img is not None:
                    rows.append(label_row(img, ch))
    if not rows:
        raise SystemExit("no panels")
    w = max(r.shape[1] for r in rows)
    rows = [r if r.shape[1] == w else cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    grid = np.vstack(rows)
    cv2.imwrite(str(OUT), grid)
    print(f"saved: {OUT}  rows={len(rows)} size={grid.shape[1]}x{grid.shape[0]}")


if __name__ == "__main__":
    main()
