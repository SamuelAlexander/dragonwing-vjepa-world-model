#!/usr/bin/env python3
"""Render the guide's video from the board's own recordings: no filming, no narration.

Every clip is the IQ-9075's output from wm_live.py (results/board-live4-*.mp4), so every
panel, word and number on screen is what the board drew. Captions only, silent audio track.
The board recorded them on 10 Dec in the app's first look; restyle_recording.py redraws their
labels, pick marks and meter in the current look into results/v4/ (run it on the three
recordings first), reading the meter off each recorded frame.

  0-7.5 s    the edit: a man vanishes mid-stride, panel 4 reads "surprised!" (+16.0)
  7.5-13 s   the same clip unedited: the walk-in is a surprise too, the vanish moment is not (+4.2)
  13-29 s    the four panels one at a time, cropped from the same recordings
  29-34 s    live from the MX Brio
  34-41 s    where it runs: two NPU cores and the CPU
  41-46 s    title, repository, license

    venv/bin/python scripts/render_video.py --out media/vjepa-world-model.mp4
    venv/bin/python scripts/render_video.py --shape 4x3 --out media/vjepa-world-model-4x3.mp4
    venv/bin/python scripts/render_video.py --shape 4x3 --part vanish --out media/clip-vanish.mp4 --gif images/clip-vanish.gif
    venv/bin/python scripts/render_video.py --shape 4x3 --part panels --out media/clip-panels.mp4 --gif images/clip-panels.gif
    venv/bin/python scripts/render_video.py --shape 4x5 --out media/vjepa-world-model-4x5.mp4
    venv/bin/python scripts/render_video.py --shape 9x16 --out media/vjepa-world-model-short.mp4
    venv/bin/python scripts/render_video.py --preview 1 5 9 12 15 31 37 45 --out media/still.png

16:9 is for YouTube, 4:3 for the README and Hackster, 4:5 for feed posts, 9:16 for Reels and
Shorts (everything inside the platforms' safe zone; --zone draws it on preview stills).

Brand v4 (petrol and copper): the footage sits on the studio brand's ground, captions are set
in its type (typo.put), one key word or number per caption in copper, a copper progress line
under the footage, rows between hairlines on the cards, the mark bone on the ground. Every
number on the cards comes from results/ (the board's logs), never typed.

Needs numpy, Pillow, fonttools, ffmpeg with libx264 (FFMPEG) and the studio brand (STUDIO,
default ~/Projects/studio).
"""
import argparse
import functools
import json
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
import tokens as T  # noqa: E402
import typo as TY  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FFMPEG = os.environ.get("FFMPEG") or ("/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else "ffmpeg")
THREADS = os.environ.get("THREADS", "4")      # ffmpeg threads: gentle on a shared Mac
SEED = 11                                     # the project's ground seed (media/brand.json)
FPS = 30
FADE = 0.35
REPO = "github.com/SamuelAlexander/dragonwing-vjepa-world-model"
CW, CH = 1440, 1080                      # the board's recordings
# ... with their overlay redrawn in the app's current look (scripts/restyle_recording.py)
REC = os.path.join(RES, "v4")
# the four panels inside a recording, each cropped to 4:3 (x, y, w, h)
QUAD = {1: (31, 12, 664, 498), 2: (745, 12, 664, 498), 3: (31, 522, 664, 498), 4: (745, 522, 664, 498)}


def z_at(log, frame):
    """The board's z for the window ending on `frame` (README numbers come from the same logs)."""
    tr = json.load(open(os.path.join(RES, log)))["surprise_trace"]
    return [t[2] for t in tr if t[0] == frame][0]


V3, O3 = "board-live4-lounge-vanish-run3", "board-live4-lounge-original-run3"
Z_VANISH, Z_ORIG = z_at(V3 + ".json", 94), z_at(O3 + ".json", 94)
Z_WALK = z_at(O3 + ".json", 69)
# the app as shipped (scripts/board_rerun.sh); the recordings shown are from 10 Dec, when its
# drawing was slower
RERUN = os.path.join(RES, "board-rerun-2026-12-24")
FPS_CAM = json.load(open(os.path.join(RERUN, "camera.json")))["fps_end_to_end"]
ENC_MS = json.load(open(os.path.join(RERUN, "camera.json")))["encoder_ms_mean"]


def _surprise_ms():
    """One surprise window on NPU core 1 (bench_surprise.py --core 1 --perf burst --runs 20)."""
    for line in open(os.path.join(RES, "bench-surprise-nf8c3s2.log")):
        if line.startswith("one surprise window"):
            return float(line.rsplit(":", 1)[1].split()[0])
    raise SystemExit("bench-surprise-nf8c3s2.log: no 'one surprise window' line")


SUR_MS = _surprise_ms()

# (clip, start s, length s, quadrant or None, [(from s, title, line, key in copper)]); a start of
# ("hold", frame) freezes that frame for the length: the board's meter shows each result for
# only about half a second (frames 104 to 108 for the vanish), too short to read; [s, frame]
# plays from s and then holds the frame (the man is still in view for the meaning map's caption)
HOLD = 106
CLIPS = [
    (V3, 0.0, HOLD / 24 + 0.02, None, [
        (0.0, "How a world model sees",
         "Meta's V-JEPA on a Dragonwing IQ-9075. Every panel is drawn by the board.", "world model"),
        (2.4, "Watch the man with the orange bag",
         "We erased him from 3.8 s on. Nothing else in the room changes.", "orange bag"),
    ]),
    (V3, ("hold", HOLD), 3.0, None, [
        (0.0, f"Surprised! +{Z_VANISH:.1f}",
         "Panel 4 is the model's prediction error. It lights up where he should have been.", f"+{Z_VANISH:.1f}"),
    ]),
    (O3, 2.4, HOLD / 24 - 2.4 + 0.02, None, [
        (0.0, "The same clip, unedited",
         f"Him walking in is a surprise too (+{Z_WALK:.1f}): something new entered the frame.", "unedited"),
    ]),
    (O3, ("hold", HOLD), 3.0, None, [
        (0.0, f"Same moment: +{Z_ORIG:.1f}",
         "He keeps walking, close to what the model expected. The meter reads \"hm?\".", f"+{Z_ORIG:.1f}"),
    ]),
    (V3, 0.3, 4.0, 1, [(0.0, "1  Tiles", "The model never sees a picture: 32 x 24 tiles of 16 x 16 pixels.", "Tiles")]),
    (O3, [2.9, HOLD], 4.4, 2, [(0.0, "2  Meaning map",
                        "Each tile becomes 768 numbers. Shown as color, the man, floor and windows separate. "
                        "Nobody labeled them.", "Meaning map")]),
    (O3, 3.0, 4.0, 3, [(0.0, "3  Find it again",
                        "Pick one tile, and every tile with similar numbers lights up.", "Find it again")]),
    (V3, ("hold", HOLD), 4.4, 4, [(0.0, "4  Surprise",
                        "V-JEPA 2 predicts the next moment's numbers. Where it is wrong, the map lights up.", "Surprise")]),
    ("board-live4-brio-grid", 2.2, 5.0, None, [
        (0.0, "Live from a USB camera", "All four panels, drawn by the board while the camera runs.", "Live"),
    ]),
]
CARDS = [("runs", 7.0), ("outro", 5.0)]
# one-idea clips for the README and Hackster (docs videos stay at 30 s or less, they become GIFs)
PARTS = {"all": (slice(None), True), "vanish": (slice(0, 4), False), "panels": (slice(4, 9), False)}


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


@functools.lru_cache(maxsize=None)
def wrap(text, weight, size, width, key=None):
    """Balanced line breaks by the brand's own advances (kerning and tracking): the fewest
    lines that fit, the key phrase kept on one line when it fits, no line ending on an article
    or preposition (TY.WEAK), no line of one word and no number split from its unit when
    another break of as many lines avoids them; among those, the most even."""
    glue = "\u00a0"                       # a number stays with its unit ("3.8 s", "32 x 24")
    text = re.sub(r"(?<=\d) (?=(?:x \d|ms\b|s\b|FPS\b))", glue, text)
    text = re.sub(r"(?<=\d\u00a0x) (?=\d)", glue, text)
    if key and key in text.replace(glue, " ") and TY.width(key, weight, size) <= width:
        i = text.replace(glue, " ").index(key)
        text = text[:i] + key.replace(" ", glue) + text[i + len(key):]
    words = [w.replace(glue, " ") for w in text.split(" ") if w]   # split() would break at the glue
    if not words:
        return []
    for n in range(1, len(words) + 1):
        best = None
        for lines in TY.breaks(words, n):
            ws = [TY.width(ln, weight, size) for ln in lines]
            if max(ws) > width and n > 1:
                continue
            lone = sum(len(ln.split()) == 1 and ln != key for ln in lines) if n > 1 else 0
            score = (TY.weak_end(lines) + lone, max(ws), -min(ws))
            if best is None or score < best[0]:
                best = (score, lines)
        if best is not None and (n == 1 and best[0][1] <= width or n > 1):
            return best[1]
    return words


def true_speed(name):
    """A camera recording was written into a 30 fps file while the app ran slower: how much
    slower, from its own log, so it plays at the speed the board ran. File sources play as shot."""
    if "brio" not in name:
        return 1.0
    return json.load(open(os.path.join(RES, name + ".json")))["fps_end_to_end"] / 30


def clip_frames(name, start, length, quad):
    if isinstance(start, tuple):           # ("hold", frame): one frame, repeated
        one = next(clip_frames_at(name, start[1], quad))
        for _ in range(int(length * FPS)):
            yield one
        return
    if isinstance(start, list):            # [from s, frame]: play up to that frame, then hold it
        s0, frame = start
        played = frame / 24 - s0
        yield from clip_frames(name, s0, played, quad)
        yield from clip_frames(name, ("hold", frame), length - played + 0.1, quad)
        return
    k = true_speed(name)
    vf = f"setpts=PTS/{k:.5f},fps={FPS}" if k != 1 else f"fps={FPS}"
    w, h = CW, CH
    if quad:
        x, y, w, h = QUAD[quad]
        vf += f",crop={w}:{h}:{x}:{y}"
    p = subprocess.Popen([FFMPEG, "-v", "error", "-ss", str(start), "-t", str(length * k + 0.1 * (k != 1)),
                          "-i", os.path.join(REC, name + ".mp4"), "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def clip_frames_at(name, frame, quad):
    vf = f"select=eq(n\\,{frame})"
    w, h = CW, CH
    if quad:
        x, y, w, h = QUAD[quad]
        vf += f",crop={w}:{h}:{x}:{y}"
    out = subprocess.run([FFMPEG, "-v", "error", "-i", os.path.join(REC, name + ".mp4"), "-vf", vf,
                          "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    yield np.frombuffer(out, np.uint8).reshape(h, w, 3)


class Frames:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.portrait = H > W
        self.tall = H / W > 1.5
        self.four3 = self.W * 3 == self.H * 4
        self.u = W / 1080 if self.portrait else H / 1080
        # 9:16: keep every word and the footage inside the Reels/Shorts safe zone
        # (220 px clear at the top, 440 at the bottom, 60 on the left and 140 on the right)
        self.sx0, self.sx1 = (60, W - 140) if self.tall else (self.px(60), W - self.px(60))
        self.sy0, self.sy1 = (220, H - 440) if self.tall else (0, H)
        self.cx = (self.sx0 + self.sx1) / 2
        self.tw = self.sx1 - self.sx0
        self.t, self.total = 0, 1          # the frame's time and the video's length, for the progress line
        # one ground per frame, chosen per shape so every caption keeps 4.5:1 (copper 3:1) at its
        # worst pixel (grounds.text_contrast): the copper light sits low, under the captions'
        # baseline or out of frame (a composition box 1.3 x the height pushes it below the edge)
        ext = (0, 0, W, round(H * 1.3))
        if self.tall:
            self.bg = self.card_bg = T.ground((W, H), "tall", seed=SEED)
        elif self.portrait:
            self.bg = self.card_bg = T.ground((W, H), "tall", ext, seed=SEED)
        elif self.four3:
            self.bg = self.card_bg = T.ground((W, H), "low", ext, seed=SEED)
        else:                              # 16:9: the text panel beside the footage, cards on `low`
            self.bg = T.ground((W, H), "panel", (H * 4 // 3, 0, W, H), seed=SEED)
            self.card_bg = T.ground((W, H), "low", ext, seed=SEED)

    def px(self, v):
        return int(round(v * self.u))

    def text(self, d, xy, s, weight, size, col, a, anchor="ls", key=None, spans=None):
        """One line in the brand's type, faded in by a; key (or spans): those words in copper."""
        if a <= 0.01:
            return 0
        al = round(255 * min(1.0, a))
        if spans is None:
            spans = TY.key_spans(s, key, T.ACCENT)
        spans = [(i, j, T.ACCENT + (al,)) for i, j, _ in spans]
        return TY.put(d, xy, s, weight, self.px(size), fill=col + (al,), anchor=anchor, spans=spans)

    def lines(self, d, x, y, s, weight, size, col, a, width, step, anchor="ls", key=None):
        """A wrapped block, one baseline every `step` units; returns the y after it."""
        ls = wrap(s, weight, self.px(size), width, key)
        # the key phrase in copper also when a line break runs through it (TY.key_spans_lines)
        for line, spans in zip(ls, TY.key_spans_lines(ls, key, T.ACCENT)):
            self.text(d, (x, y), line, weight, size, col, a, anchor, spans=spans)
            y += self.px(step)
        return y

    def progress(self, d, x1, y, x2):
        """The copper progress line under the footage: a hairline track and the time so far."""
        lt = max(2, self.px(3))
        d.rectangle((x1, y + lt // 2, x2 - 1, y + lt // 2), fill=T.LINE)
        xe = x1 + round((x2 - x1) * min(1.0, self.t / self.total))
        if xe > x1:
            d.rectangle((x1, y, xe, y + lt - 1), fill=T.ACCENT)

    def with_caption(self, clip, title, line, a, key=None):
        img = self.bg.copy()
        d = ImageDraw.Draw(img, "RGBA")              # RGBA fills blend over the ground
        pic = Image.fromarray(clip)
        if self.tall:
            cw, ch = self.tw, self.tw * 3 // 4
            y0 = self.sy0 + 180
            img.paste(pic.resize((cw, ch), Image.LANCZOS), (self.sx0, y0))
            self.progress(d, self.sx0, y0 + ch + self.px(6), self.sx0 + cw)
            self.lines(d, self.cx, self.sy0 + 56, title, "ExtraBold", 60, T.TEXT, a, self.tw, 74, "ms", key)
            self.lines(d, self.cx, y0 + ch + 76, line, "SemiBold", 38, T.TEXT_2, a, self.tw, 52, "ms")
        elif self.four3:
            # 4:3: the footage sits above a caption band
            cw, ch = self.px(1160), self.px(870)
            x0, y0 = (self.W - cw) // 2, self.px(20)
            img.paste(pic.resize((cw, ch), Image.LANCZOS), (x0, y0))
            self.progress(d, x0, y0 + ch + self.px(4), x0 + cw)
            tl = wrap(title, "ExtraBold", self.px(40), cw, key)
            ll = wrap(line, "SemiBold", self.px(28), cw)
            total = len(tl) * self.px(48) + self.px(14) + len(ll) * self.px(38)
            y = y0 + ch + (self.H - y0 - ch - total) / 2 + self.px(34)
            y = self.lines(d, self.W / 2, y, title, "ExtraBold", 40, T.TEXT, a, cw, 48, "ms", key)
            self.lines(d, self.W / 2, y + self.px(14), line, "SemiBold", 28, T.TEXT_2, a, cw, 38, "ms")
        elif self.portrait:
            cw = self.W
            ch = cw * 3 // 4
            y0 = self.px(250)
            img.paste(pic.resize((cw, ch), Image.LANCZOS), (0, y0))
            self.progress(d, 0, y0 + ch + self.px(6), cw)
            tl = wrap(title, "ExtraBold", self.px(54), self.W - self.px(120), key)
            ty = y0 - self.px(60) - (len(tl) - 1) * self.px(68)
            self.lines(d, self.W / 2, ty, title, "ExtraBold", 54, T.TEXT, a, self.W - self.px(120), 68, "ms", key)
            self.lines(d, self.W / 2, y0 + ch + self.px(80), line, "SemiBold", 36, T.TEXT_2, a,
                       self.W - self.px(140), 48, "ms")
        else:
            ch = self.H
            cw = ch * 4 // 3
            img.paste(pic.resize((cw, ch), Image.LANCZOS), (0, 0))
            x, w = cw + self.px(40), self.W - cw - self.px(72)
            tl = wrap(title, "ExtraBold", self.px(42), w, key)
            ll = wrap(line, "SemiBold", self.px(30), w)
            total = len(tl) * self.px(52) + self.px(26) + len(ll) * self.px(42)
            y = self.H / 2 - total / 2 + self.px(36)
            y = self.lines(d, x, y, title, "ExtraBold", 42, T.TEXT, a, w, 52, "ls", key)
            self.lines(d, x, y + self.px(26), line, "SemiBold", 30, T.TEXT_2, a, w, 42, "ls")
            self.progress(d, x, self.H - self.px(120), self.W - self.px(32))
        self.mark(img)
        return np.asarray(img)

    def mark(self, img):
        """The mark on the ground: bone at 85 %, on the margins; 9:16 above the safe line."""
        if self.tall:
            T.paste_mark(img, self.sx0, self.sy1, "l")
        else:
            m = self.px(40)
            T.paste_mark(img, self.W - m, self.H - m, "r")

    def title(self, d, s, a, key=None):
        y = self.sy0 + 70 if self.tall else (self.px(150) if not self.portrait else self.px(260))
        self.lines(d, self.cx, y, s, "ExtraBold", 60, T.TEXT, a, self.tw, 76, "ms", key)

    def runs(self, d, t):
        self.title(d, "Where it runs on the board", ease(t / FADE), key="on the board")
        rows = [("NPU core 0", "V-JEPA 2.1 ViT-B reads every frame", f"{ENC_MS:.0f} ms"),
                ("NPU core 1", "V-JEPA 2 ViT-L predicts what comes next", f"{SUR_MS:.0f} ms"),
                ("The whole app", "All four panels, live from the camera", f"{FPS_CAM:.1f} FPS")]
        narrow = self.portrait or self.four3
        m = self.px(160) if not narrow else self.px(60)
        mr = self.W - self.sx1 if self.tall else m
        top = self.px(230) if not self.portrait else (self.sy0 + 160 if self.tall else self.px(380))
        h = self.px(190) if not self.portrait else self.px(260)
        gap = self.px(28)
        for j, (where, what, num) in enumerate(rows):
            a = ease((t - 0.4 - 0.5 * j) / FADE)
            y = top + j * (h + gap)
            if a > 0.01:                     # rows between 2 px hairlines, no cards
                al = round(255 * a)
                d.rectangle((m, y, self.W - mr, y + max(1, self.px(2)) - 1), fill=T.LINE + (al,))
                if j == len(rows) - 1:
                    yb = y + h + gap
                    d.rectangle((m, yb, self.W - mr, yb + max(1, self.px(2)) - 1), fill=T.LINE + (al,))
            self.text(d, (m, y + self.px(66)), where, "SemiBold", 32, T.TEXT_2, a)
            # the end-to-end result is the key number
            self.text(d, (m, y + self.px(130)), num, "ExtraBold", 54, T.TEXT, a,
                      key=num if j == len(rows) - 1 else None)
            if self.portrait:
                self.lines(d, m, y + self.px(196), what, "SemiBold", 34, T.TEXT_2, a, self.W - m - mr, 44)
            else:
                self.text(d, (m + self.px(480), y + self.px(130)), what, "SemiBold", 34, T.TEXT_2, a)

    def outro(self, d, t):
        cy = self.H / 2
        a = ease(t / FADE)
        size = 76 if not self.portrait else 72
        self.lines(d, self.cx, cy - self.px(190), "How a world model sees", "ExtraBold", size, T.TEXT, a,
                   self.tw, 88, "ms", key="world model")
        off = self.px(60) if self.portrait else 0
        self.text(d, (self.cx, cy - self.px(20) + off), "Meta's V-JEPA on the Dragonwing IQ-9075's NPU",
                  "SemiBold", 34 if not self.portrait else 32, T.TEXT_2, a, anchor="ms")
        # the reader's code: the repository in bone Bold, a copper rule as long as it under it
        a = ease((t - 0.6) / FADE)
        lines = [REPO] if not self.portrait else ["github.com/SamuelAlexander/", "dragonwing-vjepa-world-model"]
        lh = self.px(52)
        y1 = cy + self.px(100) + off
        tw = 0
        for j, s in enumerate(lines):
            tw = max(tw, self.text(d, (self.cx, y1 + j * lh), s, "Bold", 34, T.TEXT, a, anchor="ms"))
        ry = y1 + (len(lines) - 1) * lh + self.px(22)
        if a > 0.01:
            d.rectangle((self.cx - tw / 2, ry, self.cx + tw / 2, ry + max(2, self.px(3)) - 1),
                        fill=T.ACCENT + (round(255 * a),))
        a = ease((t - 1.2) / FADE)
        self.text(d, (self.cx, ry + self.px(90)), "Free guide and code, Apache-2.0", "SemiBold", 34,
                  T.TEXT_2, a, anchor="ms")

    def card_frame(self, name, t, length):
        img = self.card_bg.copy()
        getattr(self, name)(ImageDraw.Draw(img, "RGBA"), t)
        self.mark(img)
        out = np.asarray(img)
        tail = 0.8 if name == "outro" else 0.3
        fade = min(1.0, (length - t) / tail)
        if fade < 1.0:
            out = (np.array(T.INK) + (out - np.array(T.INK)) * max(0.0, fade)).astype(np.uint8)
        return out


def frames(fr, part="all"):
    clips, cards = PARTS[part]
    fr.total = sum(c[2] for c in CLIPS[clips])        # the progress line runs over the footage
    t0 = 0.0
    for clip, start, length, quad, caps in CLIPS[clips]:
        n = int(length * FPS)
        for k, f in enumerate(clip_frames(clip, start, length, quad)):
            if k >= n:
                break
            t = k / FPS
            cur = [c for c in caps if c[0] <= t][-1]
            nxt = [c for c in caps if c[0] > t]
            a = ease((t - cur[0]) / FADE)
            if nxt:
                a = min(a, ease((nxt[0][0] - t) / 0.25))
            if t > length - 0.25:
                a = min(a, ease((length - t) / 0.25))
            fr.t = t0 + t
            yield fr.with_caption(f, cur[1], cur[2], a, cur[3])
        t0 += length
    for name, length in (CARDS if cards else []):
        for k in range(int(length * FPS)):
            yield fr.card_frame(name, k / FPS, length)


def encoder(out, W, H):
    return subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest",
                             "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-threads", THREADS,
                             "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", out],
                            stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", default="16x9", choices=["16x9", "4x3", "4x5", "9x16"])
    ap.add_argument("--preview", type=float, nargs="*", help="write PNG stills at these times (s) instead")
    ap.add_argument("--part", default="all", choices=list(PARTS),
                    help="vanish or panels: a one-idea clip for the docs (4x3), under 30 s")
    ap.add_argument("--gif", help="also write a GIF of the output, 800 px wide")
    ap.add_argument("--zone", action="store_true", help="draw the 9:16 safe zone on preview stills")
    a = ap.parse_args()
    W, H = {"16x9": (1920, 1080), "4x3": (1440, 1080), "4x5": (1080, 1350), "9x16": (1080, 1920)}[a.shape]
    fr = Frames(W, H)
    if a.preview is not None:
        want = {int(round(s * FPS)): s for s in a.preview}
        base, _ = os.path.splitext(a.out)
        for k, f in enumerate(frames(fr, a.part)):
            if k in want:
                p = f"{base}_{a.shape}_{want.pop(k):04.1f}s.png"
                im = Image.fromarray(f)
                if a.zone:
                    ImageDraw.Draw(im).rectangle([fr.sx0, fr.sy0, fr.sx1, fr.sy1], outline=T.ALERT, width=3)
                im.save(p)
                print(p)
                if not want:
                    break
        return
    enc = encoder(a.out, W, H)
    n = 0
    for f in frames(fr, a.part):
        enc.stdin.write(np.ascontiguousarray(f).tobytes())
        n += 1
    enc.stdin.close()
    enc.wait()
    print(f"wrote {a.out}: {n} frames, {n / FPS:.1f} s")
    if a.gif:
        vf = "fps=12,scale=800:-1:flags=lanczos"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-threads", THREADS, "-i", a.out, "-lavfi",
                        vf + ",split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3",
                        a.gif], check=True)
        print(f"wrote {a.gif}: {os.path.getsize(a.gif) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
