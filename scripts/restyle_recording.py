"""Redraw a board recording's overlay in the app's current look, without re-running the board.

The lounge and camera runs were recorded on the IQ-9075 on 10 Dec with the app's first look:
blue panel numbers and pick marks, and a meter filled in its state color. The app now draws
with wm_draw.py's current look, on the same geometry (the same plates and the same meter
box), so this repaints exactly those parts of every frame:

  - the four panel labels, with wm_draw.chip;
  - panel 4's meter, with wm_draw.meter. Its level and state are read off the recorded bar,
    so every frame shows the value the board showed at that moment;
  - the picked tile and its inset (panel 1) and the found-it ring (panel 3), recolored from
    the old blue to the current pick color;
  - the background between the panels and the stats bar, with its text.

The footage, the maps and every number are the board's own; nothing is re-computed.

  venv/bin/python scripts/restyle_recording.py results/board-live4-lounge-vanish-run3.mp4 \\
      results/v4/board-live4-lounge-vanish-run3.mp4
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as BT  # noqa: E402
import wm_draw as wd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--crf", type=int, default=16)
args = ap.parse_args()

# the meter's thresholds as the app loaded them for these runs (wm_live.py --surprise tflite)
_t = json.load(open(os.path.join(ROOT, "results", "thresholds", "summary.json")))
wd.Z_HM, wd.Z_WOW = _t["z_hm"], _t["z_wow"]
wd.Z_FULL = 1.5 * wd.Z_WOW

bgr = lambda c: np.array(c[::-1], np.float32)  # noqa: E731  RGB token -> BGR
# the first look's colors (brand_tokens.py before 14 Dec)
OLD_BG, OLD_GRAY, OLD_CHIP = bgr((10, 11, 13)), bgr((150, 156, 166)), bgr((56, 62, 76))
OLD_PICK = bgr((110, 140, 255))
OLD_STATE = {"calm": bgr((52, 211, 132)), "hm": bgr((255, 178, 36)), "wow": bgr((240, 52, 58))}
NEW_BG, NEW_GRAY, NEW_PICK = bgr(BT.BG), bgr(BT.TEXT_2), bgr(BT.AZURE)

W, H = 1440, 1080
G, BAR = 12, 46                                   # wm_draw.grid with a stats bar
PW, PH = (W - 3 * G) // 2, (H - BAR - 3 * G) // 2
SPOTS = [(G, G), (2 * G + PW, G), (G, 2 * G + PH), (2 * G + PW, 2 * G + PH)]
SIZE = int(26 * H / 1080)                         # the label size grid() uses
OLD_LABEL = ImageFont.truetype(BT.FONT["Medium"], SIZE)   # the first look set labels in Medium

# panel 4's meter box inside its lens (wm_draw.meter)
BW, BH = int(PW * 0.5), int(PH * 0.035)
BX, BY = PW - BW - int(PW * 0.04), PH - BH - int(PH * 0.05)

outside = np.ones((H, W), bool)                   # the background between and under the panels
for x, y in SPOTS:
    outside[y:y + PH, x:x + PW] = False


def read_meter(frame):
    """The recorded meter: (level 0..1, state) or None when panel 4 shows no meter yet."""
    ox, oy = SPOTS[3]
    # the meter's tick at the "surprised!" line: 1 px white just above the bar, dark plate beside it
    mark = ox + BX + int(BW * wd.Z_WOW / wd.Z_FULL)
    above = frame[oy + BY - 2].astype(np.float32).mean(axis=1)
    if not (above[mark] > 150 and above[mark - 4] < 70 and above[mark + 4] < 70):
        return None
    row = frame[oy + BY + BH // 2, ox + BX:ox + BX + BW].astype(np.float32)
    d = {k: np.abs(row - c).max(axis=1) for k, c in OLD_STATE.items()}
    d["chip"] = np.abs(row - OLD_CHIP).max(axis=1)
    near = {k: v < 45 for k, v in d.items()}
    if (near["chip"] | near["calm"] | near["hm"] | near["wow"]).mean() < 0.8:
        return None
    states = [k for k in OLD_STATE if near[k].sum() > 2]
    if not states:
        return 0.0, "calm"
    state = max(states, key=lambda k: near[k].sum())
    return (np.nonzero(near[state])[0].max() + 1) / BW, state


def z_for(level, state):
    """A z the app would draw as this level in this state (level is clipped at Z_FULL)."""
    z = level * wd.Z_FULL
    lo, hi = {"calm": (-1e9, wd.Z_HM - 1e-3), "hm": (wd.Z_HM, wd.Z_WOW - 1e-3),
              "wow": (wd.Z_WOW, 1e9)}[state]
    return float(np.clip(z, lo, hi))


def recolor(frame, region, old, new, tol=30):
    """Swap a drawn color (with its anti-aliased edge) for another inside region (x, y, w, h)."""
    x, y, w, h = region
    sub = frame[y:y + h, x:x + w]
    core = (np.abs(sub.astype(np.float32) - old).max(axis=2) < tol).astype(np.uint8)
    if not core.any():
        return
    ring = cv2.dilate(core, np.ones((5, 5), np.uint8))
    base = cv2.inpaint(sub, ring, 3, cv2.INPAINT_TELEA).astype(np.float32)
    p = sub.astype(np.float32)
    v = old - base
    a = np.clip((p - base) * v, None, None).sum(axis=2) / np.maximum((v * v).sum(axis=2), 1)
    a = np.clip(a, 0, 1)[..., None] * ring[..., None]
    sub[:] = np.clip(p + a * (new - old), 0, 255).astype(np.uint8)


def restyle(frame):
    # the background and the stats bar: text alpha from the old gray, then the new colors
    p = frame[outside].astype(np.float32)
    v = OLD_GRAY - OLD_BG
    a = np.clip(((p - OLD_BG) * v).sum(axis=1) / (v * v).sum(), 0, 1)[:, None]
    frame[outside] = np.clip(p + (1 - a) * (NEW_BG - OLD_BG) + a * (NEW_GRAY - OLD_GRAY), 0, 255).astype(np.uint8)
    # the pick marks on the footage of panels 1 and 3
    for i in (0, 2):
        x, y = SPOTS[i]
        recolor(frame, (x, y, PW, PH), OLD_PICK, NEW_PICK)
    txt = wd.Text()
    m = read_meter(frame)
    if m is not None:
        ox, oy = SPOTS[3]
        wd.meter(frame[oy:oy + PH, ox:ox + PW], z_for(*m), PW, PH, txt, ox, oy)
    for i, (x, y) in enumerate(SPOTS):
        name = wd.LENSES[i][0]
        nw = wd.font(SIZE, True).getlength(str(i + 1))
        pad, gap, hgt = int(SIZE * 0.6), int(SIZE * 0.55), int(SIZE * 1.9)
        old_x1 = x + 12 + pad + nw + gap + OLD_LABEL.getlength(name) + pad
        cv2.rectangle(frame, (x + 12, y + 12), (int(old_x1) + 1, y + 12 + hgt), BT.bgr(BT.BG), -1)
        wd.chip(frame, txt, x, y, i + 1, name, SIZE)
    frame[:] = txt.draw(frame)
    return m


cap = cv2.VideoCapture(args.src)
fps = cap.get(cv2.CAP_PROP_FPS)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                        "-crf", str(args.crf), "-preset", "slow", "-pix_fmt", "yuv420p", args.out],
                       stdin=subprocess.PIPE)
n, states, seq = 0, {}, ""
while True:
    ok, frame = cap.read()
    if not ok:
        break
    assert frame.shape[:2] == (H, W), frame.shape
    m = restyle(frame)
    states[m[1] if m else "none"] = states.get(m[1] if m else "none", 0) + 1
    seq += {"calm": "c", "hm": "h", "wow": "W"}[m[1]] if m else "."
    enc.stdin.write(frame.tobytes())
    n += 1
enc.stdin.close()
if enc.wait():
    sys.exit("ffmpeg failed")
print(f"{args.out}: {n} frames at {fps:g} fps; meter states {states}")
print("per frame (. none, c calm, h hm?, W surprised!):", seq)
if "." in seq.lstrip("."):
    sys.exit("the meter vanished mid-clip: check read_meter")
