#!/usr/bin/env python3
"""Make the guide's one-idea clips: a 4:3 GIF for the README and MP4s in three shapes.

Each clip is one definition below: which frames to play, where to pause, and what the caption
says. Every frame is drawn once and composed three times by render_video.Frames.with_caption();
the GIF is cut from the 4:3 MP4.

  edit       the test clip and its edited copy side by side (test-data/lounge-*.mp4)
  meaning    panel 2 on the basketball clip                 (cached features, PyTorch)
  find       panel 3 on the basketball clip                 (cached features, PyTorch)
  calm       footage and panel 4: a dunk that stays calm    (cached features, PyTorch)
  jumpcut    footage and panel 4: 1.7 s cut out of a clip   (cached features, PyTorch)
  walkin     panel 4 of the board's recording of the unedited lounge clip (results/v4/)
  dashboard  the dashboard layout, lens by lens             (cached features, PyTorch)
  live       the 2x2 from a webcam, the board's recording at the speed it ran (results/v4/)

    venv/bin/python scripts/scene_clips.py edit walkin dashboard live
    venv/bin/python scripts/scene_clips.py meaning find calm --video basketball-game.mp4
    venv/bin/python scripts/scene_clips.py jumpcut --video desk.mp4 --start 1905 --cut 1990,2030
    venv/bin/python scripts/scene_clips.py calm --video basketball-game.mp4 --preview 1 4 --out-dir /tmp/look

--video, --start and --cut are the ones the features were cached with (scripts/wm_extract.py).
Writes images/clip-NAME.gif and media/clips/clip-NAME-{4x3,4x5,9x16}.mp4. Every number in a
caption is read from the cached scores, the board's log or the videos themselves.
Needs what render_video.py needs, plus OpenCV.
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_video as RV  # noqa: E402
import wm_draw as wd  # noqa: E402

ROOT = RV.ROOT
SHAPES = {"4x3": (1440, 1080), "4x5": (1080, 1350), "9x16": (1080, 1920)}
W, H = 1440, 1080                  # the 4:3 picture handed to with_caption()
GAP = 12
PANE = (W - GAP) // 2              # two portrait panes side by side
COMPUTER = "PyTorch on a computer"
BOARD = "Recorded on the IQ-9075"


# ------------------------------------------------------------------ sources: frame t -> something to draw
def video_frames(path, start=0, cut=None):
    """Frames from `start` on, without the frames cut[0]..cut[1] (as wm_common.read_clip)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    i = start
    while True:
        ok, f = cap.read()
        if not ok:
            return
        if not (cut and cut[0] <= i <= cut[1]):
            yield f
        i += 1


class Cached:
    """A clip with cached PyTorch features, fed to wm_draw's explainer frame by frame."""

    def __init__(self, name, video, start=0, cut=None, tiles=None, control=None):
        self.video, self.start, self.cut = video, start, cut
        z = np.load(os.path.join(ROOT, "cache", f"{name}_feat.npz"))
        self.feats, self.fps, self.enc_ms = z["feats"], float(z["fps"]), z["ms"]
        self.box = [int(v) for v in z["box"]]
        self.T, self.gh, self.gw, self.dim = self.feats.shape
        s = np.load(os.path.join(ROOT, "cache", f"{name}_surprise.npz"))
        self.ends, self.sur_ms = s["ends"], s["ms"]
        maps = s["maps"].mean(1)
        norm = wd.SurpriseNorm()
        # the usual error comes from the clip itself, or from its unedited control (as in
        # surprise_summary.py, the README's numbers)
        c = np.load(os.path.join(ROOT, "cache", f"{control}_surprise.npz")) if control else s
        norm.fixed(c["vals"], c["maps"].mean(1))
        self.windows = [norm(v, m) for v, m in zip(s["vals"], maps)]
        self.z = np.array([z for _, z in self.windows])
        self.pca = wd.fit_pca(self.feats)
        self.tiles = tiles            # (first, last) tile column: a portrait slice of the picture

    def surprise_at(self, t):
        k = np.searchsorted(self.ends, t, side="right") - 1
        return (None, None) if k < 0 else self.windows[k]

    def run(self, picks):
        """Yield (t, explainer) for every frame; picks: {frame: (x, y)}."""
        c0, c1 = self.tiles or (0, self.gw)
        ex = wd.Explainer(c1 - c0, self.gh, self.fps, pca=self.pca)
        x0, y0, cw, ch = self.box
        for t, f in zip(range(self.T), video_frames(self.video, self.start, self.cut)):
            crop = f[y0:y0 + ch, x0:x0 + cw]
            m, z = self.surprise_at(t)
            if self.tiles:
                crop = crop[:, c0 * cw // self.gw:c1 * cw // self.gw]
                if m is not None:
                    m = m[:, c0 * m.shape[1] // self.gw:c1 * m.shape[1] // self.gw]
            if t in picks:
                ex.set_pick(*picks[t])
            ex.update(crop, self.feats[t][:, c0:c1], (m, z))
            yield t, ex


# ------------------------------------------------------------------ drawing: only layout, the lenses are wm_draw's
def tag(img, txt, x, y, s, size=34):
    """A plain label on an ink plate; (x, y) is its bottom-left corner."""
    pad, h = int(size * 0.55), int(size * 1.7)
    w = int(wd.font(size).getlength(s)) + 2 * pad
    cv2.rectangle(img, (x, y - h), (x + w, y), wd.BG, -1)
    txt.add((x + pad, y - h / 2), s, size, wd.WHITE, False, "lm")


def lens(ex, i, source=COMPUTER):
    txt = wd.Text()
    img = ex.render_lens(i, W, H, txt, 0, 0).copy()
    wd.chip(img, txt, 0, 0, i + 1, wd.LENSES[i][0], 46)
    if source:
        tag(img, txt, 12, H - 12, source)
    return txt.draw(img)


def pair(left, right, txt=None, tags=("", "")):
    img = np.full((H, W, 3), wd.BG, np.uint8)
    txt = txt or wd.Text()
    for x, p, s in ((0, left, tags[0]), (PANE + GAP, right, tags[1])):
        img[:, x:x + PANE] = p
        if s:
            tag(img, txt, x + 12, 12 + int(46 * 1.9), s, 46)
    return img, txt


def footage_and_surprise(ex):
    txt = wd.Text()
    x = PANE + GAP
    img, _ = pair(ex.cam(PANE, H), ex.lens_surprise(PANE, H, txt, x, 0), txt, ("Video", ""))
    wd.chip(img, txt, x, 0, 4, wd.LENSES[3][0], 46)
    tag(img, txt, 12, H - 12, COMPUTER)
    return txt.draw(img)


# ------------------------------------------------------------------ the clips
# A clip returns (beats, frames): beats is the timeline, [(frame, seconds, view, caption)], and
# frames yields (frame, draw) in order, draw(view) giving the 4:3 picture.
def play(a, b, fps, cap, view=None):
    return [(t, 1 / fps, view, cap) for t in range(a, b)]


def clip_edit(a):
    paths = [os.path.join(ROOT, "test-data", f"lounge-{n}.mp4") for n in ("original", "vanish")]
    fps = cv2.VideoCapture(paths[0]).get(cv2.CAP_PROP_FPS)
    # the edit starts where the difference between the two files jumps (before it, only compression)
    diff = [np.abs(p[::8, ::8].astype(int) - q[::8, ::8]).mean()
            for p, q in zip(*(video_frames(p) for p in paths))]
    gone = int(np.argmax(np.diff(diff))) + 1
    print(f"edit: the files differ from frame {gone} ({diff[gone - 1]:.2f} -> {diff[gone]:.2f})")
    before = ("Watch the edited side",
              "Both sides play the same waiting hall video, frame for frame.", "edited side")
    after = ("Erased while he is walking",
             f"In the edited copy he is gone from {gone / fps:.1f} s on. In the original he keeps walking.", "Erased")
    x0 = 860                       # the part of the 1920 px frame he crosses
    beats = play(gone - 30, gone - 1, fps, before) + [(gone - 1, 0.7, None, before), (gone, 2.2, None, after)] \
        + play(gone + 1, gone + 14, fps, after) + [(gone + 14, 0.8, None, after)]

    def frames():
        for t, (p, q) in enumerate(zip(*(video_frames(p) for p in paths))):
            def draw(_, p=p, q=q):
                img, txt = pair(p[:, x0:x0 + PANE], q[:, x0:x0 + PANE], None, ("Original", "Edited"))
                return txt.draw(img)
            yield t, draw
    return beats, frames()


def cached(src, picks, draw):
    for t, ex in src.run(picks):
        yield t, (lambda view, ex=ex: draw(ex, view))


def clip_meaning(a):
    src = Cached("basketball", a.video, a.start)
    cap = ("Every player gets the same color",
           f"V-JEPA turns each tile into {src.dim} numbers. Similar numbers, similar color. "
           "Nobody labeled the players.", "same color")
    return play(45, 170, src.fps, cap), cached(src, {}, lambda ex, _: lens(ex, 1))


PICK_FIND = (60, (0.672, 0.70))     # the back of the yellow number 34


def clip_find(a):
    src = Cached("basketball", a.video, a.start)
    t0, xy = PICK_FIND
    one = ("Pick a tile on a jersey", f"The model describes this tile with {src.dim} numbers.", "a tile")
    rest = ("The other players light up", "Every tile with similar numbers glows, on both teams, "
            "while they run.", "light up")

    def draw(ex, view):
        if view != "pick":
            return lens(ex, 2)
        img = ex.cam(W, H).copy()
        r = ex._tile_rect(ex.q_tile[0], ex.q_tile[1], W, H)
        cv2.rectangle(img, (r[0] - 4, r[1] - 4), (r[2] + 4, r[3] + 4), wd.BG, 10)
        cv2.rectangle(img, (r[0] - 4, r[1] - 4), (r[2] + 4, r[3] + 4), wd.WHITE, 5)
        txt = wd.Text()
        tag(img, txt, 12, H - 12, COMPUTER)
        return txt.draw(img)
    beats = [(t0, 1.5, "pick", one), (t0, 0.6, None, rest)] + play(t0 + 1, t0 + 110, src.fps, rest)
    return beats, cached(src, {t0: xy}, draw)


def clip_calm(a):
    src = Cached("basketball", a.video, a.start, tiles=(0, 16))
    cap = ("A fast dunk stays calm",
           f"The camera pans and players leap, yet the score peaks at +{src.z.max():.1f} in the whole clip. "
           f"\"Surprised!\" starts at +{wd.Z_WOW:.0f}.", "calm")
    return (play(86, 160, src.fps, cap) + [(160, 2.0, None, cap)],
            cached(src, {}, lambda ex, _: footage_and_surprise(ex)))


def clip_jumpcut(a):
    if not a.cut:
        raise SystemExit("jumpcut needs --cut A,B")
    src = Cached("desk_cut", a.video, a.start, a.cut, tiles=(10, 26))
    at = a.cut[0] - a.start           # the first frame after the cut
    k = int(np.argmax(src.z))
    peak = int(src.ends[k])
    before = ("Watch for the jump",
              f"We cut {(a.cut[1] - a.cut[0] + 1) / src.fps:.1f} s out of this video.", "jump")
    after = (f"Surprised! +{src.z[k]:.1f}",
             "He is suddenly in a new position, with no movement in between. The model predicted "
             "something else.", f"+{src.z[k]:.1f}")
    beats = play(at - 54, at, src.fps, before) + play(at, peak, src.fps, after) \
        + [(peak, 2.8, None, after)] + play(peak + 1, int(src.ends[k + 1]), src.fps, after)
    return beats, cached(src, {}, lambda ex, _: footage_and_surprise(ex))


def clip_walkin(a):
    path = os.path.join(RV.REC, RV.O3 + ".mp4")
    fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS)
    x, y, w, h = RV.QUAD[4]

    def alert(f):                     # the meter's red chip, where wm_draw.meter() puts it
        m = f[y + int(0.86 * h):y + int(0.95 * h), x + int(0.45 * w):x + int(0.65 * w)].astype(int)
        return (np.abs(m - np.array(wd.ALERT_FILL)).max(2) < 25).mean() > 0.15
    red = [t for t, f in enumerate(video_frames(path)) if alert(f)]
    run = [t for t in red if t - red[0] == red.index(t)]
    hold = (run[0] + run[-1] + 1) // 2
    print(f"walkin: panel 4 reads \"surprised!\" on frames {run[0]}-{run[-1]} (all: {red}); holding {hold}")
    before = ("Nothing in this video is edited",
              "This is panel 4 on a plain waiting hall video. Watch the right edge.", "Nothing")
    after = (f"Surprised! +{RV.Z_WALK:.1f}",
             "A man walks in, and that is enough. The model did not predict someone new in the frame.",
             f"+{RV.Z_WALK:.1f}")
    beats = play(hold - 34, run[0], fps, before) + play(run[0], hold, fps, after) \
        + [(hold, 3.0, None, after)] + play(hold + 1, run[-1] + 1, fps, after)

    def frames():
        for t, f in enumerate(video_frames(path)):
            def draw(_, f=f):
                img, txt = cv2.resize(f[y:y + h, x:x + w], (W, H), interpolation=cv2.INTER_CUBIC), wd.Text()
                tag(img, txt, 12, H - 12, BOARD)
                return txt.draw(img)
            yield t, draw
    return beats, frames()


def clip_dashboard(a):
    src = Cached("lounge_vanish", os.path.join(ROOT, "test-data", "lounge-vanish.mp4"),
                 control="lounge_original")
    stop = 88                         # he is in full view; the edit removes him four frames later
    peak = int(src.ends[int(np.argmax(src.z))])
    rows = [("Encoder", f"V-JEPA 2.1 ViT-B, {src.gw}x{src.gh} tiles"),
            ("Per frame", f"{np.median(src.enc_ms[1:]):.0f} ms (Mac MPS)"),
            ("Predictor", f"V-JEPA 2 ViT-L, {np.median(src.sur_ms[1:]):.0f} ms")]
    cap = ("Each panel on its own",
           "The dashboard shows the four panels full size, in turn. Drawn on a computer.",
           "on its own")

    def draw(ex, view):
        d = ex.dashboard(view, rows, footer="Drawn on a computer, not the IQ-9075")
        img = np.full((H, W, 3), wd.BG, np.uint8)
        d = cv2.resize(d, (W, W * 9 // 16), interpolation=cv2.INTER_AREA)
        y = (H - d.shape[0]) // 2
        img[y:y + d.shape[0]] = d
        return img
    beats = play(stop - 18, stop, src.fps, cap, 0) + [(stop, s, i, cap) for i, s in ((0, 0.5), (1, 1.4), (2, 1.4))] \
        + play(stop + 1, peak, src.fps, cap, 3) + [(peak, 2.0, 3, cap)]
    return beats, cached(src, {stop: (0.734, 0.396)}, draw)


def clip_live(a):
    name, bar = "board-live4-brio-grid", 46            # wm_draw's stats bar under the grid
    path = os.path.join(RV.REC, name + ".mp4")
    # the file is written at 30 fps but the app drew fewer: play it at the speed it ran
    fps = json.load(open(os.path.join(RV.RES, name + ".json")))["fps_end_to_end"]
    x, y, w, h = RV.QUAD[4]
    rows = slice(y + int(0.86 * h), y + int(0.98 * h))
    meter = [f[rows, x + w // 2:x + w].astype(int) for f in video_frames(path)]
    wake = 1 + int(np.argmax([np.abs(q - p).mean() for p, q in zip(meter, meter[1:])]))
    print(f"live: panel 4's meter appears on frame {wake}; played at {fps} FPS")
    before = ("The app on a webcam", "Drawn live by the IQ-9075, at the speed it ran. Panel 4 is still warming up.",
              "webcam")
    after = ("A quiet room reads calm", "Nothing moves, so the next moment is easy to predict.", "calm")
    beats = play(wake - 16, wake, fps, before) + play(wake, wake + 40, fps, after)

    def frames():
        for t, f in enumerate(video_frames(path)):
            def draw(_, f=f):          # the bar is left out: its frame rate is from an older build
                img = np.full((H, W, 3), wd.BG, np.uint8)
                img[bar // 2:H - bar // 2] = f[:H - bar]
                return img
            yield t, draw
    return beats, frames()


CLIPS = {k[5:]: v for k, v in list(globals().items()) if k.startswith("clip_")}


# ------------------------------------------------------------------ timeline, shapes, files
def timeline(beats):
    """Every output frame as (beat index, time, caption, caption alpha)."""
    ends = np.cumsum([b[1] for b in beats])
    n = int(round(ends[-1] * RV.FPS))
    owner = np.minimum(np.searchsorted(ends, (np.arange(n) + 0.5) / RV.FPS), len(beats) - 1)
    caps = [beats[i][3] for i in owner]
    cuts = [k for k in range(1, n) if caps[k] != caps[k - 1]]
    out = []
    for k in range(n):                # the first caption is there from frame 0, a GIF's still
        a = 1.0
        for c in cuts:
            a = min(a, RV.ease((k - c) / RV.FPS / RV.FADE) if k >= c else RV.ease((c - k) / RV.FPS / 0.25))
        out.append((int(owner[k]), k / RV.FPS, caps[k], a))
    return out, n / RV.FPS


def pictures(beats, frames, wanted):
    """The 4:3 picture of each wanted beat, in order."""
    t, draw = -1, None
    for i in wanted:
        while t < beats[i][0]:
            t, draw = next(frames)
        yield draw(beats[i][2])


def compose(fr, img, t, total, cap, a):
    fr.t, fr.total = t, total
    return fr.with_caption(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cap[0], cap[1], a, cap[2])


# The basketball camera never stops, so every pixel of every GIF frame changes: these three get
# a light denoise and no dither to stay under 4 MB, with as many colors as fit. The palette counts
# whole frames, or the captions, which stand still, would lose theirs. The MP4s are untouched.
MOVING = {"meaning": 128, "find": 96, "calm": 96}


def gif(src, out, moving):
    colors, clean, dither = (moving, ",hqdn3d=4:4:8:8", "none") if moving else (256, "", "bayer:bayer_scale=4")
    vf = (f"fps=10,scale=800:-1:flags=lanczos{clean},split[a][b];"
          f"[a]palettegen=max_colors={colors}:stats_mode=full[p];[b][p]paletteuse=dither={dither}:diff_mode=rectangle")
    subprocess.run([RV.FFMPEG, "-v", "error", "-y", "-threads", RV.THREADS, "-i", src, "-lavfi", vf, out], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", choices=list(CLIPS))
    ap.add_argument("--video", help="the video the features were cached from (meaning, find, calm, jumpcut)")
    ap.add_argument("--start", type=int, default=0, help="its first cached frame")
    ap.add_argument("--cut", type=lambda s: tuple(int(v) for v in s.split(",")), help="frames A,B left out")
    ap.add_argument("--preview", type=float, nargs="*", help="only write stills at these times (s), in every shape")
    ap.add_argument("--zone", action="store_true", help="draw the 9:16 safe zone on the stills")
    ap.add_argument("--out-dir", help="write everything here instead of images/ and media/clips/")
    ap.add_argument("--gif-only", action="store_true", help="cut the GIF again from the 4:3 MP4")
    a = ap.parse_args()
    img_dir = a.out_dir or os.path.join(ROOT, "images")
    mp4_dir = a.out_dir or os.path.join(ROOT, "media", "clips")
    os.makedirs(mp4_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    for name in a.clips:
        if name in ("meaning", "find", "calm", "jumpcut") and not a.video and not a.gif_only:
            raise SystemExit(f"{name} needs --video")
        out = {s: os.path.join(mp4_dir, f"clip-{name}-{s}.mp4") for s in SHAPES}
        if not a.gif_only:
            beats, frames = CLIPS[name](a)
            line, total = timeline(beats)
            fr = {s: RV.Frames(*wh) for s, wh in SHAPES.items()}
            if a.preview is not None:
                line = [line[min(len(line) - 1, int(s * RV.FPS))] for s in sorted(a.preview)]
                for (i, t, cap, al), img in zip(line, pictures(beats, frames, [x[0] for x in line])):
                    for s in SHAPES:
                        im = Image.fromarray(compose(fr[s], img, t, total, cap, al))
                        if a.zone and s == "9x16":
                            f = fr[s]
                            ImageDraw.Draw(im).rectangle([f.sx0, f.sy0, f.sx1, f.sy1], outline=RV.T.ALERT, width=3)
                        im.save(os.path.join(mp4_dir, f"clip-{name}-{s}_{t:04.1f}s.png"))
                print(f"{name}: {total:.1f} s, previews in {mp4_dir}")
                continue
            enc = {s: RV.encoder(out[s], *wh) for s, wh in SHAPES.items()}
            seen, pics = None, pictures(beats, frames, sorted({x[0] for x in line}))
            for i, t, cap, al in line:
                if i != seen:
                    seen, img = i, next(pics)
                for s in SHAPES:
                    enc[s].stdin.write(np.ascontiguousarray(compose(fr[s], img, t, total, cap, al)).tobytes())
            for s in SHAPES:
                enc[s].stdin.close()
                if enc[s].wait():
                    raise SystemExit(f"ffmpeg failed on {out[s]}")
            print(f"{name}: {len(line)} frames, {total:.1f} s, " + ", ".join(
                f"{s} {os.path.getsize(p) / 1e6:.1f} MB" for s, p in out.items()))
        g = os.path.join(img_dir, f"clip-{name}.gif")
        gif(out["4x3"], g, MOVING.get(name))
        print(f"{name}: {g} {os.path.getsize(g) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
