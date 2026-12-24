"""Put the author's small corner mark on a finished picture, GIF or video, then write it as a PNG,
JPEG, GIF or MP4.

  venv/bin/python scripts/add_bug.py IN OUT [--corner br] [--margin 0.015]

Use it for pictures made by tools outside this repo (the article tables) and for frames cut
from the board's recordings; the repo's own renderers draw the mark themselves.

The mark goes bottom-right (3.5 % of the height, 35 % white). On the board's 2x2 recordings
the bottom-right of the frame is panel 4's surprise meter, so a margin of 0.015 drops the
mark into the dark status strip under the panels, where it covers nothing a viewer reads.
Run it once per file: it does not check whether the input already carries the mark.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402

FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"
ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--margin", type=float, default=0.03)
ap.add_argument("--corner", default="br", choices=["br", "bl", "tr", "tl"])
ap.add_argument("--pad-bottom", type=int, default=0,
                help="stills: add this many px of background at the bottom for the mark to sit in")
a = ap.parse_args()

if os.path.splitext(a.inp)[1].lower() in (".png", ".jpg", ".jpeg"):
    im = Image.open(a.inp).convert("RGB")
    if a.pad_bottom:
        grown = Image.new("RGB", (im.width, im.height + a.pad_bottom), T.BG)
        grown.paste(im, (0, 0))
        im = grown
    T.paste_bug(im, margin=a.margin, corner=a.corner)
    im.save(a.out, quality=90) if a.out.lower().endswith((".jpg", ".jpeg")) else im.save(a.out)
    print("wrote", a.out)
    sys.exit(0)

info = json.loads(subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                                  "stream=width,height,r_frame_rate", "-of", "json", a.inp],
                                 capture_output=True, check=True).stdout)["streams"][0]
W, H, fps = info["width"], info["height"], info["r_frame_rate"]
dec = subprocess.Popen([FFMPEG, "-v", "error", "-i", a.inp, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       stdout=subprocess.PIPE)
raw_in = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", fps, "-i", "-"]
if a.out.endswith(".gif"):
    enc_args = ["-lavfi", "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3"]
else:
    enc_args = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", *raw_in, *enc_args, a.out], stdin=subprocess.PIPE)
n = 0
shade = T.BugShade(margin=a.margin, corner=a.corner)
while True:
    buf = dec.stdout.read(W * H * 3)
    if len(buf) < W * H * 3:
        break
    im = Image.fromarray(np.frombuffer(buf, np.uint8).reshape(H, W, 3))
    T.paste_bug(im, color=shade(im), margin=a.margin, corner=a.corner)
    enc.stdin.write(im.tobytes())
    n += 1
enc.stdin.close()
enc.wait()
dec.wait()
print("wrote", a.out, n, "frames")
