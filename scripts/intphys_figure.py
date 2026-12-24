"""Chart one IntPhys quadruplet: four renders of one scene, two possible and two impossible,
and V-JEPA 2's surprise over time for each.

  venv/bin/python scripts/intphys_figure.py --block O1 --quad 01 OUT.png
      [--root test-data/intphys/dev]

Needs results/intphys/<block>.json from scripts/intphys_eval.py. The thumbnails are the
frame where the impossible movies differ most from the possible ones.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as BT  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--block", default="O1")
ap.add_argument("--quad", default="01")
ap.add_argument("--root", default="test-data/intphys/dev")
ap.add_argument("--fps", type=float, default=15.0)
args = ap.parse_args()

for w in ("SemiBold", "Bold"):
    font_manager.fontManager.addfont(BT.FONT[w])
plt.rcParams.update({"font.family": "Montserrat", "font.weight": "semibold"})
hx = BT.hexcode

recs = {r["quad"]: r for r in json.load(open(os.path.join(ROOT, "results", "intphys", f"{args.block}.json")))}
rec = recs[args.quad]
movies = sorted(rec["movies"], key=lambda m: (not m["possible"], m["movie"]))


def frames(m):
    paths = sorted(glob.glob(os.path.join(args.root, args.block, args.quad, m["movie"], "scene", "*.png")))
    return np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths])


fr = {m["movie"]: frames(m) for m in movies}
pos = [fr[m["movie"]] for m in movies if m["possible"]]
imp = [fr[m["movie"]] for m in movies if not m["possible"]]
diff = np.abs(imp[0].astype(np.float32) - pos[0].astype(np.float32)).mean(axis=(1, 2, 3))
t_ev = int(np.argmax(diff))

fig = plt.figure(figsize=(12, 5.2), dpi=120)
fig.patch.set_facecolor(hx(BT.BG))
gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.25, 3.2], wspace=0.12, hspace=0.22)
for k, m in enumerate(movies):
    ax = fig.add_subplot(gs[k // 2, k % 2])
    ax.imshow(fr[m["movie"]][t_ev])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(hx(BT.ACCENT) if not m["possible"] else hx(BT.LINE))
        s.set_linewidth(3)
    ax.set_title(("possible" if m["possible"] else "impossible"),
                 color=hx(BT.TEXT), fontsize=10)
ax = fig.add_subplot(gs[:, 3])
ax.set_facecolor(hx(BT.BG))
for s in ax.spines.values():
    s.set_visible(False)
ax.grid(axis="y", color=hx(BT.LINE), lw=1)
ax.tick_params(colors=hx(BT.TEXT_2), labelsize=10, length=0)
for m in movies:
    col = hx(BT.TEXT_2) if m["possible"] else hx(BT.ACCENT)
    ax.plot(np.array(m["ends"]) / args.fps, m["vals"], color=col, lw=2,
            label="possible" if m["possible"] else "impossible")
ax.axvline(t_ev / args.fps, color=hx(BT.ARROW), lw=1)
h, lab = ax.get_legend_handles_labels()
keep = {l: hh for hh, l in zip(h, lab)}
ax.legend(keep.values(), keep.keys(), loc="upper left", frameon=False, fontsize=11, labelcolor=hx(BT.TEXT))
ax.set_xlabel("seconds into the movie", color=hx(BT.TEXT_2), fontsize=10)
ax.set_ylabel("prediction error (L1)", color=hx(BT.TEXT_2), fontsize=10)
fig.savefig(args.out, facecolor=fig.get_facecolor(), bbox_inches="tight")
# the corner mark, bottom right
from PIL import Image  # noqa: E402
_im = Image.open(args.out).convert("RGB")
BT.paste_bug(_im)
_im.save(args.out)
print("wrote", args.out, "event frame", t_ev)
