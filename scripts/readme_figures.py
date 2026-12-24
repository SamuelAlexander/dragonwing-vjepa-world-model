"""Cut the README's stills out of the rendered explainer videos (results/explainer/*_hero.mp4).

  venv/bin/python scripts/wm_render.py lounge_vanish test-data/lounge-vanish.mp4 --layout hero \
      --pick 0.734,0.396 --pick-frame 88 --out-dir results/explainer
  venv/bin/python scripts/wm_render.py basketball basketball-game.mp4 --layout hero \
      --pick 0.203,0.6875 --pick-frame 155 --out-dir results/explainer
  venv/bin/python scripts/readme_figures.py

(the picks are the tiles of the 2026-12-10 renders, recovered by matching frames; the
basketball clip is the stock clip the features were cached from)

Writes images/lounge-strip.jpg and images/panel-{tiles,meaning,find}.jpg.
The frame numbers are picked by eye from the renders; change them here, not by hand.
"""
import os

import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "results", "explainer")
IMG = os.path.join(ROOT, "images")
W, H, G = 1440, 1080, 12
PW, PH = (W - 3 * G) // 2, (H - 3 * G) // 2
SPOTS = [(G, G), (2 * G + PW, G), (G, 2 * G + PH), (2 * G + PW, 2 * G + PH)]
BG = T.bgr(T.BG)          # the explainer's own background (brand v4 ink)


def frame(name, t):
    cap = cv2.VideoCapture(os.path.join(EXP, f"{name}_hero.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, t)
    ok, im = cap.read()
    if not ok:
        raise SystemExit(f"{name}: no frame {t}")
    return im


def panel(im, i):
    x, y = SPOTS[i]
    return im[y:y + PH, x:x + PW]


def save(path, im, q=88, corner="br"):
    """Write a still with the corner mark in a corner that covers nothing the reader reads."""
    pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    T.paste_bug(pil, corner=corner)
    im = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(IMG, path), im, [cv2.IMWRITE_JPEG_QUALITY, q])
    print("wrote", path, im.shape[1], "x", im.shape[0])


os.makedirs(IMG, exist_ok=True)
# three moments, side by side with a gap: tracked, just vanished, a second later
strip = [cv2.resize(frame("lounge_vanish", t), (720, 540), interpolation=cv2.INTER_AREA)
         for t in (89, 98, 120)]
gap = np.full((540, 12, 3), BG, np.uint8)
save("lounge-strip.jpg", np.hstack([strip[0], gap, strip[1], gap, strip[2]]), corner="bl")
b = frame("basketball", 155)
for i, name in enumerate(("tiles", "meaning", "find")):
    save(f"panel-{name}.jpg", panel(b, i), corner="bl" if name == "tiles" else "br")  # tiles: bright floor at br
