from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    args = sys.argv[1:]
    if args and args[0].endswith(".mp4"):
        vid = Path(args[0])
        secs = [float(x) for x in args[1:]] or [6.0, 15.0, 24.0]
    else:
        vid = ROOT / "outputs" / "zeroshot" / "our_sam3_ensemble_video.mp4"
        secs = [float(x) for x in args] or [6.0, 15.0, 24.0]
    if not vid.is_absolute():
        vid = ROOT / vid
    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {vid}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    print(f"{vid.name}: fps={fps:.1f} total_frames={total:.0f} dur={total / fps:.1f}s", flush=True)
    for s in secs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps))
        ok, fr = cap.read()
        if ok:
            out = ROOT / "outputs" / "zeroshot" / f"_{vid.stem}_t{int(s)}.jpg"
            cv2.imwrite(str(out), fr)
            print(f"saved {out}", flush=True)
        else:
            print(f"fail at {s}s", flush=True)
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
