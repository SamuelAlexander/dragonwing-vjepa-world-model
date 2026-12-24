"""The author's brand tokens (v4, petrol and copper, since 14 Dec 2026) for the Python renderers here
(OpenCV, Pillow). Same values as the studio brand's tokens.py, tokens.css and fine.py.

    import brand_tokens as T
    cv2.rectangle(img, p1, p2, T.bgr(T.AZURE), 5)

A copy, not an import across repos, because the app (wm_live.py, wm_draw.py) runs on the board.
The media renderers (render_video.py, surprise_curve.py, intphys_anim.py) also use the studio
brand itself (grounds, type, layouts) through STUDIO, on the Mac only.
"""
import os

# the brand surface: cards, charts, the panel beside footage
INK = (13, 23, 21)            # #0D1715  darkest; label plates on footage; letterbox
PETROL = (23, 40, 37)         # #172825
PETROL_LIT = (29, 51, 46)     # #1D332E
TEAL = (34, 74, 68)           # #224A44  the cool lift of a ground; no text on its core
OXIDE = (112, 43, 27)         # #702B1B  only in the grounds
COPPER_LIGHT = (184, 88, 44)  # #B8582C  only in the grounds
BG = INK
LINE = (49, 74, 69)           # #314A45  hairlines, plate borders, chart grid
HAZE = (111, 144, 138)        # #6F908A  connectors, baseline bars
TEXT = (242, 244, 238)        # #F2F4EE  bone
TEXT_2 = (172, 190, 185)      # #ACBEB9  secondary
ACCENT = (236, 138, 70)       # #EC8A46  copper: what an image is about; never on footage, never a state
ACCENT_DEEP = (168, 82, 28)   # #A8521C  copper on the light sheet
LAGOON = (103, 192, 213)      # #67C0D5  chart series after copper and bone
SAGE = (165, 211, 155)        # #A5D39B
MAUVE = (184, 126, 153)       # #B87E99
SERIES = (ACCENT, TEXT, LAGOON, SAGE, MAUVE)

# on footage only (never the accent): fine lines in their own colors
AZURE = (30, 158, 255)        # #1E9EFF  the default: owned, picked, one class
PINK = (255, 122, 200)        # #FF7AC8
AQUA = (84, 220, 232)         # #54DCE8  zones and counting lines
VIOLET = (167, 139, 250)      # #A78BFA
LIME = (198, 242, 78)         # #C6F24E

# states: only for what they mean, on both surfaces
OK = (78, 214, 140)           # #4ED68C  resolved, all clear
WARN = (250, 202, 52)         # #FACA34  a running timer; here "hm?"
ALERT = (240, 52, 58)         # #F0343A  an alert: its box, the chip's frame; here "surprised!"
ALERT_FILL = (178, 24, 32)    # #B21820  the one solid alert chip, behind bone Bold text

# v1 names, mapped to the nearest v4 color so older code still runs
PANEL = PETROL
CARD = PETROL_LIT
CARD_OURS = TEAL
CHIP = LINE
ARROW = HAZE
OURS_LINE = TEXT_2
ACCENT_LINE = ACCENT
ACCENT_GLOW = OXIDE

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
FONT = {w: os.path.join(FONT_DIR, f"Montserrat-{w}.ttf")
        for w in ("Regular", "Medium", "SemiBold", "Bold", "ExtraBold")}

# The S-A-M mark: the corner bug on footage and stills (paste_bug); on a brand ground the
# studio's tokens.paste_mark places it.
LOGO_DIR = os.path.join(os.path.dirname(FONT_DIR), "images", "logo")
LOGO = {"white": os.path.join(LOGO_DIR, "sam-mark-white-512.png"),
        "black": os.path.join(LOGO_DIR, "sam-mark-black-512.png")}


def paste_logo(img, cx, top, size, alpha=1.0, color="white"):
    """Draw the mark on a Pillow RGB image, centered on x=cx, its top at y=top, size px
    square, faded by alpha (0 to 1, for fade-ins)."""
    from PIL import Image
    mark = Image.open(LOGO[color]).convert("RGBA").resize((size, size), Image.LANCZOS)
    if alpha < 1.0:
        mark.putalpha(mark.getchannel("A").point(lambda a: round(a * max(0.0, alpha))))
    img.paste(mark, (round(cx - size / 2), round(top)), mark)
    return img


def bug_box(W, H, frac=0.035, margin=0.03, right=None, bottom=None, corner="br"):
    """Where the corner mark's ink sits in a W x H frame: (x1, y1, x2, y2)."""
    mark_h = frac * H
    mark_w = mark_h * 104 / 117.779
    right = W if right is None else right
    bottom = H if bottom is None else bottom
    m = margin * H
    x1 = right - m - mark_w if corner[1] == "r" else m
    y1 = bottom - m - mark_h if corner[0] == "b" else m
    return round(x1), round(y1), round(x1 + mark_w), round(y1 + mark_h)


def corner_luma(img, **box):
    """Mean luma (0 to 1) of what the corner mark would sit on."""
    from PIL import ImageStat
    return ImageStat.Stat(img.convert("L").crop(bug_box(*img.size, **box))).mean[0] / 255


def paste_bug(img, frac=0.035, alpha=0.35, margin=0.03, color="auto", right=None, bottom=None,
              corner="br"):
    """The corner mark: its height frac of the frame height, at alpha, in a corner ("br", "bl",
    "tr", "tl") with a margin (fraction of the height). right and bottom move the box it sits
    in (for the 9:16 safe zone). color "auto" is white over a dark corner and black over a
    light one (luma above 0.6); a number from 0 (white) to 1 (black) blends them, which is
    what BugShade gives video frames. Every published picture carries exactly one."""
    box = dict(frac=frac, margin=margin, right=right, bottom=bottom, corner=corner)
    if color == "auto":
        color = "black" if corner_luma(img, **box) > 0.6 else "white"
    x1, y1, x2, y2 = bug_box(*img.size, **box)
    mark_h = frac * img.size[1]
    size = round(mark_h / 0.8935)            # the PNG is square, the mark 89.35 % of its side
    cx, top = (x1 + x2) / 2, y1 - (size - mark_h) / 2
    if isinstance(color, (int, float)):
        w = min(1.0, max(0.0, float(color)))
        if w < 1:
            paste_logo(img, cx, top, size, alpha * (1 - w), "white")
        if w > 0:
            paste_logo(img, cx, top, size, alpha * w, "black")
        return img
    return paste_logo(img, cx, top, size, alpha, color)


class BugShade:
    """The corner mark's color for video, so it never flickers: it turns black only when
    the corner's luma rises above 0.65 and white again only below 0.55, easing over `frames`
    frames. Call reset() at a cut.

        shade = BugShade()
        for frame in frames:
            paste_bug(frame, color=shade(frame))
    """

    def __init__(self, frames=12, **box):
        self.frames, self.box = frames, box
        self.reset()

    def reset(self):
        self.target = self.weight = None

    def __call__(self, img):
        luma = corner_luma(img, **self.box)
        if self.target is None:
            self.target = self.weight = 1.0 if luma > 0.6 else 0.0
        elif self.target == 0.0 and luma > 0.65:
            self.target = 1.0
        elif self.target == 1.0 and luma < 0.55:
            self.target = 0.0
        step = 1.0 / max(1, self.frames)
        self.weight += max(-step, min(step, self.target - self.weight))
        return self.weight


def bgr(rgb):
    """OpenCV wants BGR."""
    return rgb[2], rgb[1], rgb[0]


def hexcode(rgb):
    return "#%02X%02X%02X" % rgb
