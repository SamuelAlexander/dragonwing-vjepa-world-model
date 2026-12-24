"""Photos for the brand covers (media/brand.json, ~/Projects/studio/brand/tools/render.py).

render.py calls surprise(w, h): media/thumbs/p-surprise.png, panel 4 of the board's run-3 vanish
clip (frame 106), cropped to w x h. The board drew its v1 meter as a filled red bar along the
panel's foot; the crop stops just above it and keeps the word "surprised!" (a v4 alert is a
chip, never a block of red). The bar comes back as a v4 chip at the next board run.
"""
import os

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SURPRISE = os.path.join(ROOT, "media", "thumbs", "p-surprise.png")
BAR_TOP = 392                      # px in the 702 x 430 crop: the meter bar starts below this


def cover(im, w, h, fx=0.5, fy=0.5):
    k = max(w / im.width, h / im.height)
    im = im.resize((max(w, round(im.width * k)), max(h, round(im.height * k))), Image.LANCZOS)
    x = min(max(0, round(fx * im.width - w / 2)), im.width - w)
    y = min(max(0, round(fy * im.height - h / 2)), im.height - h)
    return im.crop((x, y, x + w, y + h))


def surprise(w, h):
    im = Image.open(SURPRISE).convert("RGB")
    return cover(im.crop((0, 0, im.width, BAR_TOP)), w, h)
