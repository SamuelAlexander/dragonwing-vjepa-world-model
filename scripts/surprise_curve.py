"""Chart: surprise over time for a normal clip and its impossible twin.

Reads cache/NAME_surprise.npz from scripts/wm_extract.py for two clips of the same scene.
Surprise is shown in units of the normal clip's own spread (robust z: median and MAD of
its windows), so "+10" means ten times further from ordinary than ordinary ever gets.

  venv/bin/python scripts/surprise_curve.py CONTROL IMPOSSIBLE OUT.png \
      --event FRAME [--labels "normal,impossible"] [--fps F] [--title TEXT]

FRAME is the first impossible frame, counted from the start of the cached clip.
Prints the peak z of each clip; the chart marks the event.

Brand v4, round 5 README chart (1600 x 900, the studio brand's charts.chart, STUDIO default
~/Projects/studio): one row per clip, the control in bone, the edit in copper, on one y scale.
Behind each line, the meter's states as full-height bands (charts.bands) with the meter's own
words: amber "hm?" from Z_HM, red "surprised!" from Z_WOW (the thresholds the README gives for
these renders). The statement's number is taken from the data.

  venv/bin/python scripts/surprise_curve.py lounge_original lounge_vanish images/surprise-lounge.png \
      --event 92 --labels "original clip,man vanishes (edit)"
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_common as wc  # noqa: E402

STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
import charts as C  # noqa: E402
import tokens as T  # noqa: E402

SEED = 11                      # the project's ground seed (media/brand.json)
Z_HM, Z_WOW = 4.0, 8.0         # the meter's words for these renders (README: calm under +4, "hm?" from +4, "surprised!" from +8)

ap = argparse.ArgumentParser()
ap.add_argument("control")
ap.add_argument("impossible")
ap.add_argument("out")
ap.add_argument("--event", type=int, required=True)
ap.add_argument("--labels", default="normal clip,impossible edit")
ap.add_argument("--fps", type=float, default=0, help="default: the clip's own, from the features cache")
ap.add_argument("--title", default="Only the edit spikes again: +{peak:.0f}",
                help="the statement over the chart; {peak} is the edit's peak")
args = ap.parse_args()

def load(name):
    z = np.load(os.path.join(wc.CACHE, f"{name}_surprise.npz"))
    return z["ends"], z["vals"]


ce, cv = load(args.control)
ie, iv = load(args.impossible)
fps = args.fps
if not fps:
    fz = os.path.join(wc.CACHE, f"{args.control}_feat.npz")
    fps = float(np.load(fz)["fps"]) if os.path.exists(fz) else 25.0
med = np.median(cv)
mad = np.median(np.abs(cv - med)) * 1.4826 + 1e-9
cz, iz = (cv - med) / mad, (iv - med) / mad
lab_c, lab_i = args.labels.split(",")
print(f"{lab_c}: peak {cz.max():+.1f} sigma; {lab_i}: peak {iz.max():+.1f} sigma at frame "
      f"{ie[int(iz.argmax())]} (event at frame {args.event}); baseline L1 {med:.4f}, MAD {mad:.4f}")

hexc = C.hexc
k = int(iz.argmax())
ev = args.event / fps
spec = {"hm": ("warn", "hm?"), "wow": ("alert", "surprised!")}


def states(z):
    return ["wow" if v >= Z_WOW else "hm" if v >= Z_HM else "calm" for v in z]


rows = [(ce / fps, cz, lab_c, T.TEXT), (ie / fps, iz, lab_i, T.ACCENT)]
x0 = min(ce[0], ie[0]) / fps
x1 = max(ce[-1], ie[-1]) / fps
lo = min(-3, cz.min(), iz.min()) - 1.5
top = max(Z_WOW + 2, iz.max(), cz.max())
hi = lo + (top - lo) / 0.68                    # headroom: the band words sit above the highest peak


def plot(fig, axes):
    fig.subplots_adjust(hspace=0.16)           # before bands() measures its words
    for r, (x, z, lab, col) in enumerate(rows):
        ax = axes[r, 0]
        ax.set_xlim(x0, x1)
        ax.set_ylim(lo, hi)
        C.bands(ax, x, states(z), spec)
        ax.axvline(ev, color=hexc(T.HAZE), lw=C.px(1.5), zorder=1)
        ax.plot(x, z, color=hexc(col), lw=C.px(3.5), zorder=3)
        ax.set_yticks([0, Z_WOW, 2 * Z_WOW] if hi > 2 * Z_WOW else [0, Z_WOW])
        ax.tick_params(labelsize=C.px(22))
        # the clip's name over the calm stretch at the left, clear of the band words
        ax.text(0.012, 0.93, lab[0].upper() + lab[1:], transform=ax.transAxes, fontsize=C.px(28),
                fontweight="bold", color=hexc(col), ha="left", va="top")
        # where the edit happens: on the edit at the foot of the line, before it (its dip follows);
        # on the original at the top, after it (its hm? band comes before, its line runs low after)
        ax.text(ev, lo + 0.5 if r else 0.93, "the edit  " if r else "  same moment", color=hexc(T.TEXT_2),
                fontsize=C.px(27), ha="right" if r else "left", va="bottom" if r else "top",
                transform=ax.transData if r else ax.get_xaxis_transform())
    axes[1, 0].set_xlabel("seconds into the clip", color=hexc(T.TEXT_2), fontsize=C.px(22))
    fig.supylabel("surprise (sigma above normal)", color=hexc(T.TEXT_2), fontsize=C.px(22), x=0.005)


title = args.title.format(peak=iz[k])
C.chart(args.out, title,
        f'Behind each line, the computer\'s meter (16-frame windows): amber "hm?" from +{Z_HM:.0f}, red "surprised!" from +{Z_WOW:.0f}',
        ["V-JEPA 2 ViT-L, 16-frame windows, scripts/surprise_curve.py", "Pexels airport lounge clip"], plot,
        left=110, bottom=70, right=10, top=16, top_pad=20, seed=SEED,
        grid=dict(nrows=2, ncols=1, sharex="col"))
print("wrote", args.out)
