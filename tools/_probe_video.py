import sys
import time

import cv2

p = sys.argv[1]
cap = cv2.VideoCapture(p)
print("opened", cap.isOpened(), flush=True)
total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"total={total} fps={fps} size={cap.get(3)}x{cap.get(4)}", flush=True)
for tgt in [1000, 100000, 400000]:
    t = time.time()
    cap.set(cv2.CAP_PROP_POS_FRAMES, tgt)
    ok, im = cap.read()
    print(f"seek {tgt}: {time.time() - t:.2f}s ok={ok}", flush=True)
cap.release()

cap2 = cv2.VideoCapture(p)
t = time.time()
c = 0
for _ in range(3000):
    if not cap2.grab():
        break
    c += 1
print(f"grab {c} frames: {time.time() - t:.2f}s ({c / max(time.time() - t, 0.01):.0f} fps)", flush=True)
cap2.release()
