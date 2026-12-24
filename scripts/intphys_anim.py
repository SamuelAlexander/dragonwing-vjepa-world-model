"""Animate one IntPhys quadruplet: the four renders play in sync while V-JEPA 2's prediction
error draws underneath, so the reader sees which events the model finds surprising.

  venv/bin/python scripts/intphys_anim.py OUT.mp4 [--block O1 --quad 07]
      [--root test-data/intphys/dev] [--gif images/intphys-o1-07.gif]

Needs results/intphys/<block>.json from scripts/intphys_eval.py (the window scores) and the
IntPhys dev set (Riochet et al. 2018, CC BY 4.0). Labels for scene O1/07 were checked by eye
against the frames; another scene needs its own LABELS.

Brand v4: the `low` ground and the mark from the studio brand (STUDIO, default
~/Projects/studio), the impossible movies in copper (the series the chart is about), the
possible ones in bone, renders in a 1 px hairline, captions on the ground (no bar).
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as BT  # noqa: E402

STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
import tokens as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG = os.environ.get("FFMPEG", "/opt/homebrew/bin/ffmpeg")
THREADS = os.environ.get("THREADS", "4")
SEED = 11                           # the project's ground seed (media/brand.json)
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--block", default="O1")
ap.add_argument("--quad", default="07")
ap.add_argument("--root", default="test-data/intphys/dev")
ap.add_argument("--gif", default=None)
ap.add_argument("--fps", type=float, default=15.0)
ap.add_argument("--hold", type=float, default=4.0)
args = ap.parse_args()

# movie id -> (label, possible). Checked by eye on O1/07: 1 stays empty, 2 a ball appears
# mid-plain at frame ~70, 3 a ball rolls in from the left and out on the right, 4 a ball
# rolls in and disappears mid-plain at frame ~68.
LABELS = {
    ("O1", "07"): {
        "1": "Nothing happens",
        "3": "A ball rolls through",
        "2": "A ball appears from nowhere",
        "4": "A ball rolls in and vanishes",
    }
}
labels = LABELS[(args.block, args.quad)]
rec = {r["quad"]: r for r in json.load(open(os.path.join(ROOT, "results", "intphys", f"{args.block}.json")))}[args.quad]
movies = sorted(rec["movies"], key=lambda m: (not m["possible"], m["movie"]))
for m in movies:
    paths = sorted(glob.glob(os.path.join(args.root, args.block, args.quad, m["movie"], "scene", "*.png")))
    m["frames"] = [Image.open(p).convert("RGB") for p in paths]
n_frames = len(movies[0]["frames"])

W, H = 1200, 900
F = {w: (lambda s, w=w: ImageFont.truetype(BT.FONT[w], s)) for w in ("SemiBold", "Bold", "ExtraBold")}

# Top: four horizon strips in a 2x2 grid. The ball is ~12 px in a 288 px render, so crop the
# band around the horizon and scale it up.
CROP = (0, 96, 288, 192)            # x0, y0, x1, y1 in the 288x288 render
SC = 1.95
TW, TH = int(288 * SC), int(96 * SC)
GX, GY0 = 24, 92
cells = [(GX, GY0), (W - GX - TW, GY0), (GX, GY0 + TH + 64), (W - GX - TW, GY0 + TH + 64)]

# Bottom: the chart.
CX0, CX1, CY0, CY1 = 96, W - 40, 600, 800
vals_all = np.concatenate([m["vals"] for m in movies])
vmin, vmax = 0.55, max(0.64, float(vals_all.max()) + 0.005)
t_max = n_frames / args.fps


def xy(t, v):
    return (CX0 + (CX1 - CX0) * t / t_max, CY1 - (CY1 - CY0) * (v - vmin) / (vmax - vmin))


def style(m):
    col = BT.ACCENT if not m["possible"] else BT.TEXT
    dashed = m["movie"] in ("3", "4")
    return col, dashed


def poly(d, pts, col, dashed):
    for a, b in zip(pts, pts[1:]):
        if not dashed:
            d.line([a, b], fill=col, width=4)
            continue
        seg = np.hypot(b[0] - a[0], b[1] - a[1])
        k = max(1, int(seg // 10))
        for i in range(0, k, 2):
            p = (a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k)
            q = (a[0] + (b[0] - a[0]) * min(i + 1, k) / k, a[1] + (b[1] - a[1]) * min(i + 1, k) / k)
            d.line([p, q], fill=col, width=4)


GROUND = T.ground((W, H), "low", (0, 0, W, round(H * 1.3)), seed=SEED)   # copper light below the ticks and caption (4.5:1 at the worst pixel)


def render(fi, caption=None):
    im = GROUND.copy()
    d = ImageDraw.Draw(im)
    d.text((GX, 24), "Possible or impossible?", font=F["ExtraBold"](36), fill=BT.TEXT)
    d.text((W - GX, 34), "IntPhys scene O1/07, V-JEPA 2 ViT-L", font=F["SemiBold"](20),
           fill=BT.TEXT_2, anchor="ra")
    t = fi / args.fps
    for k, (m, (x, y)) in enumerate(zip(movies, cells)):
        col, dashed = style(m)
        tag = "possible" if m["possible"] else "impossible"
        d.text((x, y), f"{k + 1}  {labels[m['movie']]}", font=F["Bold"](22), fill=BT.TEXT)
        d.text((x + TW, y + 2), tag, font=F["SemiBold"](18), fill=col, anchor="ra")
        strip = m["frames"][min(fi, n_frames - 1)].crop(CROP).resize((TW, TH), Image.LANCZOS)
        im.paste(strip, (x, y + 32))
        d.rectangle([x - 1, y + 31, x + TW, y + 32 + TH], outline=BT.LINE, width=1)
    # chart
    for v in np.arange(0.56, vmax, 0.02):
        p = xy(0, v)
        d.line([(CX0, p[1]), (CX1, p[1])], fill=BT.LINE, width=1)
        d.text((CX0 - 10, p[1]), f"{v:.2f}", font=F["SemiBold"](16), fill=BT.TEXT_2, anchor="rm")
    for s in range(0, int(t_max) + 1):
        p = xy(s, vmin)
        d.text((p[0], CY1 + 8), f"{s} s", font=F["SemiBold"](16), fill=BT.TEXT_2, anchor="ma")
    d.text((CX0, CY0 - 40), "How wrong the model's guess was (prediction error)", font=F["SemiBold"](20),
           fill=BT.TEXT_2)
    tags = []
    for k, m in enumerate(movies):
        col, dashed = style(m)
        ts = np.array(m["ends"]) / args.fps
        keep = ts <= t + 1e-6
        if keep.sum() < 1:
            continue
        pts = [xy(a, b) for a, b in zip(ts[keep], np.array(m["vals"])[keep])]
        poly(d, pts, col, dashed)
        j = int(np.argmax(np.array(m["vals"])[keep]))
        tags.append([pts[j][0], pts[j][1], str(k + 1), col])
    # lines that share a peak (2 and 4 are the same movie until 4's ball vanishes) share a label
    merged = []
    for tg in tags:
        for mg in merged:
            if abs(mg[0] - tg[0]) < 14 and abs(mg[1] - tg[1]) < 14:
                mg[2] += " and " + tg[2]
                break
        else:
            merged.append(tg)
    for x_, y_, txt, col in merged:
        d.text((x_ + 8, y_ - 4), txt, font=F["Bold"](20), fill=col, anchor="lb")
    px = xy(min(t, t_max), vmin)[0]
    d.line([(px, CY0 - 10), (px, CY1)], fill=BT.HAZE, width=2)
    if caption:
        d.text((W // 2, H - 30), caption, font=F["SemiBold"](22), fill=BT.TEXT, anchor="mm")
    T.paste_mark(im, W - 24, H - 18, "r")  # the mark on the ground, below the chart, clear of the axis
    return im


CAPTIONS = [
    "2 and 4 match until 4's ball vanishes, and the vanish barely moves the line.",
    "The ball appearing (3) spikes highest, but rolling in (2, possible) is nearly as high.",
    "Across 10 scenes, impossible beat possible in 18 of 40 pairs: no better than a coin.",
]
frames = [render(i) for i in range(n_frames)]
hold = int(args.hold * args.fps)
for c in CAPTIONS:
    frames += [render(n_frames - 1, c)] * hold

cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
       "-r", str(args.fps), "-i", "-", "-threads", THREADS, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", args.out]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for f in frames:
    p.stdin.write(f.tobytes())
p.stdin.close()
p.wait()
print("wrote", args.out, len(frames), "frames")
if args.gif:
    pal = args.gif + ".pal.png"
    vf = "fps=12,scale=800:-1:flags=lanczos"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", args.out, "-vf", vf + ",palettegen=stats_mode=diff",
                    pal], check=True)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", args.out, "-i", pal, "-lavfi",
                    vf + "[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3", args.gif], check=True)
    os.remove(pal)
    print("wrote", args.gif, os.path.getsize(args.gif) // 1024, "KB")
