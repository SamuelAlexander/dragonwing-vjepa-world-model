"""Make a physically impossible clip from a real one: a walking person vanishes mid-stride.

The camera is fixed, so the empty scene (a "clean plate") is the per-pixel median of the
frames before the person enters. From frame --at on, every pixel that differs from the plate
around the person (the biggest changed blob and any blob next to it, so a body split in two
by an occluder goes whole) is replaced by the plate, with a soft edge. Nothing else changes, so
the original clip is the perfect control: same scene, same motion, only the physics differs.

  venv/bin/python scripts/make_vanish.py SRC.mp4 OUT_PREFIX --at 296 \
      [--plate 0,250] [--thr 28] [--box-pad 40]

Writes OUT_PREFIX-original.mp4, OUT_PREFIX-vanish.mp4 and OUT_PREFIX-mask.jpg (a check).
"""
import argparse

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--at", type=int, required=True, help="first frame without the person")
ap.add_argument("--plate", default="0,250", help="A,B: frames with the scene empty")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--thr", type=float, default=28)
ap.add_argument("--box-pad", type=int, default=40)
ap.add_argument("--track-pad", type=int, default=120, help="px around the biggest blob")
ap.add_argument("--min-area", type=int, default=400)
ap.add_argument("--min-y", type=float, default=0.30, help="ignore changes above this height")
args = ap.parse_args()

cap = cv2.VideoCapture(args.src)
fps = cap.get(cv2.CAP_PROP_FPS)
frames = []
while True:
    ok, im = cap.read()
    if not ok:
        break
    frames.append(im)
end = len(frames) if args.end < 0 else args.end
pa, pb = (int(v) for v in args.plate.split(","))
plate = np.median(np.stack(frames[pa:pb:3]), 0).astype(np.float32)
H, W = plate.shape[:2]
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))


def person_mask(im):
    """Pixels that differ from the empty scene around the walker: the biggest changed blob, plus
    every blob within --track-pad of it, so legs split from the torso by an occluder go too."""
    d = np.abs(im.astype(np.float32) - plate).max(-1) > args.thr
    d[: int(args.min_y * H)] = False
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(d)
    if n < 2:
        return np.zeros((H, W), np.float32), None
    a = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx0, by0 = stats[a, 0], stats[a, 1]
    bx1, by1 = bx0 + stats[a, 2], by0 + stats[a, 3]
    q = args.track_pad
    keep = [a] + [i for i in range(1, n) if i != a and stats[i, cv2.CC_STAT_AREA] >= args.min_area
                  and stats[i, 0] < bx1 + q and stats[i, 0] + stats[i, 2] > bx0 - q
                  and stats[i, 1] < by1 + q and stats[i, 1] + stats[i, 3] > by0 - q]
    x = min(stats[i, 0] for i in keep)
    y = min(stats[i, 1] for i in keep)
    x1 = max(stats[i, 0] + stats[i, 2] for i in keep)
    y1 = max(stats[i, 1] + stats[i, 3] for i in keep)
    p = args.box_pad
    x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(W, x1 + p), min(H, y1 + p)
    m = np.zeros((H, W), np.uint8)
    box = d[y0:y1, x0:x1]
    m[y0:y1, x0:x1] = cv2.dilate(box, k, iterations=2)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 6)
    return np.clip(m * 1.5, 0, 1), (x0, y0, x1, y1)


def writer(path):
    for cc in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*cc), fps, (W, H))
        if vw.isOpened():
            return vw
    raise SystemExit("no mp4 encoder")


wo, wv = writer(f"{args.out}-original.mp4"), writer(f"{args.out}-vanish.mp4")
check = None
boxes = []
for t in range(args.start, end):
    im = frames[t]
    wo.write(im)
    if t >= args.at:
        m, box = person_mask(im)
        out = (im * (1 - m[..., None]) + plate * m[..., None]).astype(np.uint8)
        boxes.append((t - args.start, box))
        if check is None and box is not None:
            vis = im.copy()
            vis[m > 0.5] = (0.5 * vis[m > 0.5] + (0, 0, 127)).astype(np.uint8)
            check = np.hstack([cv2.resize(vis, (W // 2, H // 2)), cv2.resize(out, (W // 2, H // 2))])
        wv.write(out)
    else:
        wv.write(im)
wo.release()
wv.release()
if check is not None:
    cv2.imwrite(f"{args.out}-mask.jpg", check, [cv2.IMWRITE_JPEG_QUALITY, 85])
with open(f"{args.out}-boxes.txt", "w") as f:  # output frame and removed box, for checks
    f.writelines(f"{t} {b}\n" for t, b in boxes)
print(f"{end - args.start} frames at {fps:.2f} fps; vanish from frame {args.at} "
      f"({(args.at - args.start) / fps:.2f} s into the clip)")
