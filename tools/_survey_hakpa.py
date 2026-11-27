import subprocess
from pathlib import Path

import cv2
import numpy as np
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
ff = imageio_ffmpeg.get_ffmpeg_exe()
vids = ["hakpa_ch01", "hakpa_ch02", "hakpa_ch03"]
times = [0, 480, 960, 1440, 1920, 2350]
out = ROOT / "outputs" / "_hakpa_survey"
out.mkdir(parents=True, exist_ok=True)

rows = []
for v in vids:
    row = []
    for t in times:
        p = out / f"{v}_{t:04d}.jpg"
        subprocess.run(
            [ff, "-hide_banner", "-loglevel", "error", "-ss", str(t),
             "-i", str(ROOT / "datasets" / "_ext_src" / f"{v}.avi"),
             "-frames:v", "1", "-q:v", "2", str(p), "-y"],
            check=False,
        )
        im = cv2.imread(str(p))
        if im is None:
            im = np.zeros((216, 384, 3), np.uint8)
        im = cv2.resize(im, (384, 216))
        cv2.putText(im, f"{v[-2:]} {t // 60}m", (6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        row.append(im)
    rows.append(np.hstack(row))
grid = np.vstack(rows)
gp = out / "survey_grid.jpg"
cv2.imwrite(str(gp), grid)
print("saved", gp, grid.shape, flush=True)
