"""Cut the stills that come straight from the board's run-3 recordings, with the author's corner mark.

  venv/bin/python scripts/board_stills.py

Writes images/board-vanish.jpg (frame 104 of the edited and the original clip, side by side)
and media/thumbs/hackster-cover-4x3.png (frame 106 of the edited clip, the Hackster cover, scaled
to the brand's Hackster size, 1600 x 1200).
The mark sits in the dark status strip under the panels (margin 0.015), clear of panel 4's
meter. images/hackster/how-this-works.html shows the middle of board-vanish.jpg, which
leaves this mark out of view, so the diagram still carries one mark.
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG = os.environ.get("FFMPEG", "/opt/homebrew/bin/ffmpeg")
V3 = os.path.join(ROOT, "results", "v4", "board-live4-lounge-vanish-run3.mp4")  # restyle_recording.py
O3 = os.path.join(ROOT, "results", "v4", "board-live4-lounge-original-run3.mp4")


def frame(path, n):
    out = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vf", f"select=eq(n\\,{n})", "-vframes", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return Image.fromarray(np.frombuffer(out, np.uint8).reshape(1080, 1440, 3))


side = Image.new("RGB", (1920, 720))
side.paste(frame(V3, 104).resize((960, 720), Image.LANCZOS), (0, 0))
side.paste(frame(O3, 104).resize((960, 720), Image.LANCZOS), (960, 0))
T.paste_bug(side, margin=0.015)
side.save(os.path.join(ROOT, "images", "board-vanish.jpg"), quality=90)
print("wrote images/board-vanish.jpg")

cover = frame(V3, 106).resize((1600, 1200), Image.LANCZOS)     # brand format table: Hackster cover
T.paste_bug(cover, margin=0.015)
os.makedirs(os.path.join(ROOT, "media", "thumbs"), exist_ok=True)
cover.save(os.path.join(ROOT, "media", "thumbs", "hackster-cover-4x3.png"))
print("wrote media/thumbs/hackster-cover-4x3.png")
