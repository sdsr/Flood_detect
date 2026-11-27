from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import imageio


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("usage: extract_video_imageio.py <video> <outdir> [num_frames]")
    path = sys.argv[1]
    outdir = Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    outdir.mkdir(parents=True, exist_ok=True)

    reader = imageio.get_reader(path)
    meta = reader.get_meta_data()
    fps = meta.get("fps", 30.0) or 30.0
    dur = meta.get("duration", 0) or 0
    nframes = int(dur * fps) if dur else 0
    if nframes <= 0:
        try:
            nframes = reader.count_frames()
        except Exception:
            nframes = 0
    print(f"fps={fps} duration={dur} nframes={nframes}", flush=True)
    if nframes <= 0:
        raise SystemExit("could not determine frame count")

    idxs = np.linspace(0, max(nframes - 1, 0), n).astype(int)
    saved = 0
    for j, idx in enumerate(idxs):
        try:
            frame = reader.get_data(int(idx))  # RGB
        except Exception as exc:  # noqa: BLE001
            print(f"  {j + 1}/{n} idx={idx} FAIL {type(exc).__name__}", flush=True)
            continue
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ms = int(idx / fps * 1000)
        out = outdir / f"v_{int(idx):08d}_{ms:08d}ms.jpg"
        cv2.imwrite(str(out), bgr)
        saved += 1
        print(f"  {j + 1}/{n} idx={idx} saved {out.name}", flush=True)
    reader.close()
    print(f"saved {saved} frames to {outdir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
