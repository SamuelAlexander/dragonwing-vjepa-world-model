"""Render the explainer from cached features: the 2x2 grid, the dashboard and the hero.

The drawing lives in scripts/wm_draw.py, shared with the live app on the board; this script
feeds it a clip whose features (and surprise) scripts/wm_extract.py cached on the Mac.

Run from the project root, after scripts/wm_extract.py:
  venv/bin/python scripts/wm_render.py NAME VIDEO [--start N --end M --cut A,B]
      [--cx X] [--layout grid|dashboard|hero|both|all] [--pick X,Y] [--pick-frame T]
      [--label TEXT] [--out-dir DIR]

  grid       the 2x2 with a stats bar (live-app look, 1440x1080)
  dashboard  one big lens plus a side rail (1920x1080); jumps to Surprise when surprised
  hero       the 2x2 without the bar, for the social clip
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_common as wc  # noqa: E402
import wm_draw as wd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("video")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--cut", default="")
ap.add_argument("--layout", default="both")
ap.add_argument("--pick", default="face", help="face, or X,Y as fractions of the 4:3 frame")
ap.add_argument("--pick-frame", type=int, default=0)
ap.add_argument("--label", default="", help="source note for the stats bar")
ap.add_argument("--out-dir", default=os.path.join(wc.ROOT, "results", "look-test"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

# ------------------------------------------------------------------ data
cut = tuple(int(v) for v in args.cut.split(",")) if args.cut else None
frames, _ = wc.read_clip(args.video, args.start, args.end, cut)
fz = np.load(os.path.join(wc.CACHE, f"{args.name}_feat.npz"))
feats, fps, box, enc_ms = fz["feats"], float(fz["fps"]), fz["box"], fz["ms"]
x0, y0, cw, ch = (int(v) for v in box)
crops = [f[y0:y0 + ch, x0:x0 + cw] for f in frames][: len(feats)]
T, GH, GW, D = feats.shape
sp_path = os.path.join(wc.CACHE, f"{args.name}_surprise.npz")
sp = np.load(sp_path) if os.path.exists(sp_path) else None
print(f"{args.name}: {T} frames, {GW}x{GH} tiles, surprise {'yes' if sp is not None else 'no'}")

pt = min(max(args.pick_frame, 0), T - 1)
if args.pick == "face":
    fc = wc.face_center(crops[pt])
    pick = (fc[0] / cw, fc[1] / ch) if fc else (0.5, 0.45)
else:
    pick = tuple(float(v) for v in args.pick.split(","))

# surprise: one baseline for the whole clip; each window's map is held until the next one
norm = wd.SurpriseNorm()
if sp is not None:
    ends, smaps, svals = sp["ends"], sp["maps"].mean(1), sp["vals"]
    norm.fixed(svals, smaps)
    win_of = np.searchsorted(ends, np.arange(T), side="right") - 1  # latest window <= t
    per_window = [norm(v, m) for v, m in zip(svals, smaps)]
    zs = np.array([z for _, z in per_window])


def surprise_at(t):
    if sp is None or win_of[t] < 0:
        return None
    return per_window[win_of[t]]


def stats_line():
    s = f"V-JEPA 2.1 ViT-B  ·  {GW}x{GH} tiles  ·  {np.median(enc_ms[1:]):.0f} ms/frame"
    if sp is not None:
        s += f"  ·  V-JEPA 2 ViT-L predictor  ·  {np.median(sp['ms'][1:]):.0f} ms/window"
    return s + "  ·  Mac preview" + (f"  ·  {args.label}" if args.label else "")


def rail_rows():
    rows = [("Encoder", f"V-JEPA 2.1 ViT-B, {GW}x{GH} tiles"),
            ("Per frame", f"{np.median(enc_ms[1:]):.0f} ms (Mac MPS)")]
    if sp is not None:
        rows.append(("Predictor", f"V-JEPA 2 ViT-L, {np.median(sp['ms'][1:]):.0f} ms"))
    return rows


def dashboard_lens(t, dwell):
    """Cycle through the four lenses; jump to Surprise around any moment the model is surprised."""
    if sp is not None:
        for k in range(max(0, t - int(fps)), min(T, t + int(fps))):
            s = surprise_at(k)
            if s is not None and s[1] >= wd.Z_WOW:
                return 3
    return min(3, t // dwell)


def writer(path, size):
    for cc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*cc), fps, size)
        if w.isOpened():
            return w
    raise RuntimeError("no video writer")


# ------------------------------------------------------------------ render
pca = wd.fit_pca(feats)
layouts = {"both": ["grid", "dashboard"], "all": ["grid", "dashboard", "hero"]}.get(
    args.layout, [args.layout])
for lay in layouts:
    out = os.path.join(args.out_dir, f"{args.name}_{lay}.mp4")
    size = (1920, 1080) if lay == "dashboard" else (1440, 1080)
    vw = writer(out, size)
    ex = wd.Explainer(GW, GH, fps, pca=pca)
    ex.set_pick(*pick)
    dwell = max(1, T // 4)  # the dashboard render cycles through all four lenses
    stills = {T // 4, T // 2, (3 * T) // 4}
    if sp is not None:  # and the most surprising moment
        stills.add(int(min(T - 1, ends[int(np.argmax(zs))])))
    # the picked tile is taken at --pick-frame: replay the frames before it without a query
    for t in range(T):
        if t == pt:
            ex.set_pick(*pick)
        ex.update(crops[t], feats[t], surprise_at(t) or (None, None))
        if lay == "dashboard":
            img = ex.dashboard(dashboard_lens(t, dwell), rail_rows(),
                               subtitle="Meta V-JEPA 2.1", footer="Drawn on a computer, not the IQ-9075")
        else:
            img = ex.grid(stats_line() if lay == "grid" else None)
        vw.write(img)
        if t in stills:
            cv2.imwrite(out.replace(".mp4", f"_{t:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    vw.release()
    print("wrote", out)
