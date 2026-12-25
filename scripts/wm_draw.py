"""The explainer's look: the four lenses, the 2x2 grid and the dashboard, frame by frame.

Shared by the offline renderer (scripts/wm_render.py, features cached on the Mac) and the
live app (scripts/wm_live.py, features from the IQ-9075's NPU). Only NumPy, OpenCV and
Pillow: no PyTorch, so it runs on the board as it is.

  1 Tiles           the frame as the model receives it: 16x16-pixel tiles
  2 Meaning map     each tile's embedding projected onto three PCA axes, shown as color
  3 Find it again   cosine similarity of every tile to one picked tile, and where it went
  4 Surprise        V-JEPA 2's prediction error for the newest frames, plus a meter

Feed it one frame at a time with Explainer.update(crop, feats[, surprise]); then draw with
grid() or dashboard(). Everything that needs history (color smoothing, the similarity
scale, the surprise baseline) is kept inside, so a file and a camera behave the same.
"""
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import brand_tokens as BT

PATCH = 16

# ------------------------------------------------------------------ maps
def fit_pca(feats, n_fit=32):
    """One PCA per clip, so a color means the same thing in every frame."""
    feats = np.asarray(feats)
    d = feats.shape[-1]
    sub = feats[:: max(1, len(feats) // n_fit)].reshape(-1, d).astype(np.float32)
    mu = sub.mean(0)
    _, _, vt = np.linalg.svd(sub - mu, full_matrices=False)
    comp = vt[:3].T
    proj = (sub - mu) @ comp
    return mu, comp, proj.mean(0), proj.std(0) + 1e-6


def pca_colors(f, pca):
    """Three PCA axes as RGB, with a soft (tanh) contrast so the colors stay saturated."""
    mu, comp, m, s = pca
    gh, gw, d = f.shape
    p = ((f.reshape(-1, d).astype(np.float32) - mu) @ comp - m) / (1.2 * s)
    return (0.5 + 0.5 * np.tanh(p)).reshape(gh, gw, 3)


def saturate(bgr, k=1.35):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * k, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def tint_with_detail(colors, cam_bgr):
    """The model's colors, lit by the camera image so edges and texture stay readable."""
    h, w = cam_bgr.shape[:2]
    up = np.clip(cv2.resize(colors.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
    lum = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lum = cv2.normalize(lum, None, 0, 1, cv2.NORM_MINMAX)
    return saturate((np.clip(up * (0.45 + 0.75 * lum[..., None]), 0, 1) * 255).astype(np.uint8))


def guided_upsample(low, guide_bgr, r, eps):
    """He et al.'s guided filter: upsample a coarse map so its edges follow the image's."""
    h, w = guide_bgr.shape[:2]
    p = cv2.resize(low.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    if p.ndim == 2:
        p = p[..., None]
    i = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    k = (2 * r + 1, 2 * r + 1)
    mean_i = cv2.boxFilter(i, -1, k)
    var_i = cv2.boxFilter(i * i, -1, k) - mean_i * mean_i
    out = np.empty_like(p)
    for c in range(p.shape[2]):
        pc = p[..., c]
        mean_p = cv2.boxFilter(pc, -1, k)
        cov = cv2.boxFilter(i * pc, -1, k) - mean_i * mean_p
        a = cov / (var_i + eps)
        b = mean_p - a * mean_i
        out[..., c] = cv2.boxFilter(a, -1, k) * i + cv2.boxFilter(b, -1, k)
    return out[..., 0] if out.shape[2] == 1 else out


def unit(f):
    return f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-6)


def query_from(feat, qx, qy, k=1):
    """Mean of a (2k+1)^2 neighborhood of tiles around the picked one, normalized."""
    gh, gw, d = feat.shape
    ys, xs = slice(max(0, qy - k), min(gh, qy + k + 1)), slice(max(0, qx - k), min(gw, qx + k + 1))
    v = unit(feat[ys, xs].astype(np.float32)).reshape(-1, d).mean(0)
    return v / (np.linalg.norm(v) + 1e-6)


def fit(img, w, h):
    """Scale to cover w x h, then center-crop (no stretching)."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    r = cv2.resize(img, (max(w, int(round(iw * s))), max(h, int(round(ih * s)))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    oy, ox = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[oy:oy + h, ox:ox + w]


def crop_43(frame, cx=None):
    """The 4:3 window of a frame (centered, or on x = cx); returns (crop, box)."""
    h0, w0 = frame.shape[:2]
    if w0 * 3 >= h0 * 4:
        cw = int(round(h0 * 4 / 3))
        x0 = int(np.clip((w0 / 2 if cx is None else cx) - cw / 2, 0, w0 - cw))
        return frame[:, x0:x0 + cw], (x0, 0, cw, h0)
    ch = int(round(w0 * 3 / 4))
    y0 = (h0 - ch) // 2
    return frame[y0:y0 + ch], (0, y0, w0, ch)


# ------------------------------------------------------------------ colors and text
BG = BT.bgr(BT.BG)  # every color and font from the brand tokens (BGR for OpenCV)
WHITE = BT.bgr(BT.TEXT)
GRAY = BT.bgr(BT.TEXT_2)
DIM = BT.bgr(BT.ARROW)
ACCENT = BT.bgr(BT.AZURE)  # on footage: the picked tile and where it is found (brand v4: azure, never copper)
COPPER = BT.bgr(BT.ACCENT)  # the brand accent, only on the dashboard's rail (brand surface)
LINE = BT.bgr(BT.LINE)
OK, WARN, ALERT = BT.bgr(BT.OK), BT.bgr(BT.WARN), BT.bgr(BT.ALERT)
ALERT_FILL = BT.bgr(BT.ALERT_FILL)
_fonts = {}

# the surprise meter, in robust standard deviations above the clip's usual error.
# Ordinary motion stays under +4; a jump cut hit +18 and a vanishing man +16 (results/surprise-summary.json).
Z_HM, Z_WOW, Z_FULL = 4.0, 8.0, 12.0

LENSES = [("Tiles", "The model sees 16x16-pixel tiles, not a picture"),
          ("Meaning map", "Each tile's meaning as color. No labels given"),
          ("Find it again", "Tiles that mean the same as the picked tile"),
          ("Surprise", "Where the next moment broke its prediction")]


def font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(BT.FONT["Bold" if bold else "SemiBold"], size)
    return _fonts[key]


class Text:
    """Collect text for one frame, then draw it all with PIL in one pass."""

    def __init__(self):
        self.items = []

    def add(self, xy, s, size, color=WHITE, bold=False, anchor="la"):
        self.items.append((xy, s, size, color, bold, anchor))

    def draw(self, img):
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for xy, s, size, c, bold, anchor in self.items:
            d.text(xy, s, font=font(size, bold), fill=(c[2], c[1], c[0]), anchor=anchor)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def chip(img, txt, ox, oy, n, label, size):
    """Numbered tag: an opaque ink plate, bone number and name (brand v4 labels)."""
    f, fb = font(size), font(size, True)
    nw = fb.getlength(str(n))
    tw = f.getlength(label)
    pad, gap, hgt = int(size * 0.6), int(size * 0.55), int(size * 1.9)
    x1, y1 = ox + 12 + pad + nw + gap + tw + pad, oy + 12 + hgt
    cv2.rectangle(img, (ox + 12, oy + 12), (int(x1), y1), BG, -1)
    txt.add((ox + 12 + pad, oy + 12 + hgt / 2), str(n), size, WHITE, True, "lm")
    txt.add((ox + 12 + pad + nw + gap, oy + 12 + hgt / 2), label, size, WHITE, False, "lm")


def meter(img, z, w, h, txt=None, ox=0, oy=0):
    """Panel 4's meter in the bottom right of a w x h lens (shared by the app and
    restyle_recording.py, which redraws it over the board's 10 Dec recordings)."""
    bw, bh = int(w * 0.5), int(h * 0.035)
    bx, by = w - bw - int(w * 0.04), h - bh - int(h * 0.05)
    level = float(np.clip(z / Z_FULL, 0, 1))
    pad = int(h * 0.02)
    # brand v4: an opaque ink plate; calm in bone, "hm?" in amber (warn), "surprised!" is the
    # app's alert: one solid chip (alert fill, bone Bold, a 2 px alert frame) round the word.
    # The level is a line on a hairline track, never a filled block of a state color.
    cv2.rectangle(img, (bx - pad, by - int(h * 0.075)), (bx + bw + pad, by + bh + pad), BG, -1)
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), LINE, 1)
    col = WHITE if z < Z_HM else (WARN if z < Z_WOW else ALERT)
    lt = max(3, bh // 3)
    cy = by + bh // 2
    cv2.rectangle(img, (bx, cy - lt // 2), (bx + int(bw * level), cy + lt // 2), col, -1)
    mark = bx + int(bw * Z_WOW / Z_FULL)
    cv2.line(img, (mark, by - 4), (mark, by + bh + 4), WHITE, 1)
    word = "calm" if z < Z_HM else ("hm?" if z < Z_WOW else "surprised!")
    size = int(h * 0.042)
    ty = by - int(h * 0.014)                      # the word's descender line
    if z >= Z_WOW:
        # the chip is sized from the word's own ink box, with equal padding on all sides,
        # and sits a gap above the meter track; the word moves to the chip's center
        l, t, r, b = font(size, True).getbbox(word, anchor="ld")
        cp = max(4, int(size * 0.28))
        y2c = by - max(3, int(h * 0.012))
        y1c = y2c - (b - t) - 2 * cp
        ty = y2c - cp - b
        x1c, x2c = bx + l - cp, bx + r + cp
        cv2.rectangle(img, (x1c, y1c), (x2c, y2c), ALERT_FILL, -1)
        cv2.rectangle(img, (x1c, y1c), (x2c, y2c), ALERT, 2)
    if txt is not None:
        txt.add((ox + bx, oy + ty), word, size,
                WARN if Z_HM <= z < Z_WOW else WHITE, z >= Z_WOW, "ld")


class SurpriseNorm:
    """Turn raw prediction errors into 'how unusual is this', against a baseline.

    fixed():  baseline from a whole clip (offline renders)
    running:  baseline from every window seen so far (live); silent for the first `warm`."""

    def __init__(self, warm=8, keep=256):
        self.vals, self.maps, self.warm = deque(maxlen=keep), deque(maxlen=keep), warm
        self.frozen = None

    def fixed(self, vals, maps):
        vals = np.asarray(vals)
        med = np.median(vals)
        mad = np.median(np.abs(vals - med)) * 1.4826 + 1e-6
        base = np.median(maps, axis=0)
        ex_hi = np.percentile(np.clip(np.asarray(maps) - base, 0, None), 99.5) + 1e-6
        self.frozen = (med, mad, base, ex_hi)

    def __call__(self, val, emap):
        """emap [gh, gw] per-tile error of one window -> (0..1 excess map, z), or (None, None)."""
        if self.frozen is None:
            self.vals.append(val)
            self.maps.append(emap)
            if len(self.vals) < self.warm:
                return None, None
            v = np.asarray(self.vals)
            med = np.median(v)
            mad = np.median(np.abs(v - med)) * 1.4826 + 1e-6
            base = np.median(np.stack(self.maps), axis=0)
            ex_hi = np.percentile(np.clip(np.stack(self.maps) - base, 0, None), 99.5) + 1e-6
        else:
            med, mad, base, ex_hi = self.frozen
        return np.clip((emap - base) / ex_hi, 0, 1), float((val - med) / mad)


# ------------------------------------------------------------------ the explainer
class Explainer:
    def __init__(self, gw, gh, fps, pca=None, pick=None):
        self.gw, self.gh, self.fps = gw, gh, fps
        self.pca = pca                  # fitted outside (offline) or from the first frames (live)
        self.pca_buf = []
        self.color = None
        self.pick = pick                # (x, y) as fractions of the 4:3 frame, or None
        self.q = None                   # query vector of the picked tile
        self.q_tile = None              # (tx, ty) and a thumbnail of it
        self.q_age = 0
        self.sim_hist = deque(maxlen=int(4 * fps))
        self.tpos, self.found, self.smax = None, False, 0.0
        self.inset_tiles = None
        self.surprise_map, self.z = None, None
        self.z_hist = deque(maxlen=int(6 * fps))
        self.crop, self.feat, self.sims = None, None, None
        self.t = 0

    # -------------------------------------------------------------- state
    def set_pick(self, fx, fy):
        """Pick the tile under (fx, fy), fractions of the 4:3 frame; used on the next update."""
        self.pick, self.q = (fx, fy), None

    def update(self, crop, feat, surprise=None):
        """crop: the 4:3 BGR frame; feat [gh, gw, d]; surprise: (excess map, z) or None."""
        self.crop, self.feat, self.t = crop, feat.astype(np.float32), self.t + 1
        self._cams = {}
        if self.inset_tiles is None:
            self.inset_tiles = self._choose_inset_tiles(crop)
        # meaning map: PCA from the first frames, then frozen; smoothed over time
        if self.pca is None:
            self.pca_buf.append(feat.astype(np.float16))
            if len(self.pca_buf) >= 16:
                self.pca = fit_pca(np.stack(self.pca_buf))
                self.pca_buf = []
        if self.pca is not None:
            c = pca_colors(feat, self.pca)
            self.color = c if self.color is None else 0.7 * c + 0.3 * self.color
        # find it again
        if self.q is None:
            fx, fy = self.pick if self.pick else (0.5, 0.45)
            qx = int(np.clip(fx * self.gw, 0, self.gw - 1))
            qy = int(np.clip(fy * self.gh, 0, self.gh - 1))
            self.q = query_from(self.feat, qx, qy)
            self.q_tile = (qx, qy, self._thumb(crop, qx, qy))
            self.q_age, self.tpos = 0, None
            self.sim_hist.clear()
        self.q_age += 1
        self.sims = unit(self.feat) @ self.q
        self.sim_hist.append(self.sims)
        hist = np.stack(self.sim_hist)
        self.s_lo, self.s_hi = np.percentile(hist, 80), np.percentile(hist, 99.8) + 1e-6
        s = cv2.GaussianBlur(self.sims.astype(np.float32), (3, 3), 0)
        y, x = np.unravel_index(np.argmax(s), s.shape)
        self.found = bool(s[y, x] >= self.s_lo + 0.55 * (self.s_hi - self.s_lo))
        p = np.array([x + 0.5, y + 0.5])
        self.tpos = p if self.tpos is None or not self.found else 0.6 * p + 0.4 * self.tpos
        self.smax = float(self.sims.max())
        # surprise
        if surprise is not None:
            self.surprise_map, self.z = surprise
        self.z_hist.append(self.z)

    def _thumb(self, src, qx, qy, side=120):
        h, w = src.shape[:2]
        x0, y0 = max(0, int((qx - 1) * w / self.gw)), max(0, int((qy - 1) * h / self.gh))
        x1, y1 = min(w, int((qx + 2) * w / self.gw)), min(h, int((qy + 2) * h / self.gh))
        return cv2.resize(src[y0:y1, x0:x1], (side, side), interpolation=cv2.INTER_NEAREST)

    def _choose_inset_tiles(self, frame):
        """Four tiles worth magnifying, chosen once: well lit, textured, spread apart, and
        above the inset strip (which covers the bottom quarter of panel 1)."""
        gw, gh = self.gw, self.gh
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (gw * 16, gh * 16),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        tiles = small.reshape(gh, 16, gw, 16).transpose(0, 2, 1, 3)
        mean, std = tiles.mean(axis=(2, 3)), tiles.std(axis=(2, 3))
        score = std * ((mean > 50) & (mean < 230))  # no black crowd, no blown-out windows
        score[int(0.7 * gh):] = 0
        picks = []
        for _ in range(4):
            y, x = np.unravel_index(np.argmax(score), score.shape)
            picks.append(((x + 0.5) / gw, (y + 0.5) / gh))
            yy, xx = np.ogrid[:gh, :gw]
            score[(yy - y) ** 2 + (xx - x) ** 2 < (gw // 5) ** 2] = 0  # spread them out
        return picks

    def cam(self, w, h):
        """The camera frame at panel size, resized once per frame and shared by the lenses."""
        if (w, h) not in self._cams:
            self._cams[(w, h)] = fit(self.crop, w, h)
        return self._cams[(w, h)]

    def _tile_rect(self, tx, ty, w, h):
        return (int(tx * w / self.gw), int(ty * h / self.gh),
                int((tx + 1) * w / self.gw), int((ty + 1) * h / self.gh))

    # -------------------------------------------------------------- the four lenses
    def lens_tiles(self, w, h, inset=True):
        cam = self.cam(w, h)
        over = cam.copy()
        for i in range(1, self.gw):
            x = int(i * w / self.gw)
            cv2.line(over, (x, 0), (x, h), WHITE, 1, cv2.LINE_AA)
        for j in range(1, self.gh):
            y = int(j * h / self.gh)
            cv2.line(over, (0, y), (w, y), WHITE, 1, cv2.LINE_AA)
        img = cv2.addWeighted(over, 0.28, cam, 0.72, 0)
        if not inset:
            return img
        # a strip of magnified tiles: what the model actually gets, one 16x16 square at a time
        picks = [(int(self.tpos[0]), int(self.tpos[1]), ACCENT)] if self.found else []
        picks += [(int(fx * self.gw), int(fy * self.gh), WHITE) for fx, fy in self.inset_tiles]
        picks = picks[:5]
        n = len(picks)
        side = int(h * 0.2)
        gap = int(side * 0.12)
        sx = (w - (n * side + (n - 1) * gap)) // 2
        sy = h - side - int(h * 0.04)
        src = self.crop
        for i, (gx, gy, c) in enumerate(picks):
            r = self._tile_rect(gx, gy, w, h)
            cv2.rectangle(img, r[:2], r[2:], c, 2, cv2.LINE_AA)
            # sample the tile from the full-resolution crop, nearest-neighbor so pixels show
            sr = self._tile_rect(gx, gy, src.shape[1], src.shape[0])
            tile = cv2.resize(cv2.resize(src[sr[1]:sr[3], sr[0]:sr[2]], (16, 16),
                                         interpolation=cv2.INTER_AREA),
                              (side, side), interpolation=cv2.INTER_NEAREST)
            x = sx + i * (side + gap)
            img[sy:sy + side, x:x + side] = tile
            cv2.rectangle(img, (x - 2, sy - 2), (x + side + 1, sy + side + 1), c, 3, cv2.LINE_AA)
        return img

    def lens_meaning(self, w, h, txt=None, ox=0, oy=0):
        cam = self.cam(w, h)
        if self.color is None:
            if txt is not None:
                txt.add((ox + w / 2, oy + h / 2), "learning the colors...", int(h * 0.04), GRAY,
                        anchor="mm")
            return (cam * 0.35).astype(np.uint8)
        return tint_with_detail(self.color, cam)

    def lens_find(self, w, h):
        cam = self.cam(w, h)
        gray = cv2.cvtColor(cam, cv2.COLOR_BGR2GRAY)
        base = cv2.cvtColor((gray * 0.32).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        s = np.clip((self.sims - self.s_lo) / (self.s_hi - self.s_lo), 0, 1)
        half = cv2.resize(cam, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        up = guided_upsample(s, half, r=max(2, w // 180), eps=0.004)
        up = np.clip(cv2.resize(up, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
        heat = cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        a = (up ** 0.9)[..., None]
        img = (base * (1 - a) + heat * a).astype(np.uint8)
        if self.found:
            c = (int(self.tpos[0] * w / self.gw), int(self.tpos[1] * h / self.gh))
            rad = int(1.6 * w / self.gw)
            cv2.circle(img, c, rad, BG, 5, cv2.LINE_AA)
            cv2.circle(img, c, rad, ACCENT, 3, cv2.LINE_AA)
        if self.q_age <= int(self.fps):  # show the picked tile for a second after the pick
            r = self._tile_rect(self.q_tile[0], self.q_tile[1], w, h)
            cv2.rectangle(img, r[:2], r[2:], WHITE, 2, cv2.LINE_AA)
        return img

    def lens_surprise(self, w, h, txt=None, ox=0, oy=0):
        cam = self.cam(w, h)
        gray = cv2.cvtColor(cam, cv2.COLOR_BGR2GRAY)
        base = cv2.cvtColor((gray * 0.45).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        m, z = self.surprise_map, self.z
        if m is None or z is None:
            if txt is not None:
                txt.add((ox + w / 2, oy + h / 2), "watching... (needs 1 s of video)",
                        int(h * 0.04), GRAY, anchor="mm")
            return base
        up = np.clip(cv2.resize(cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0), (w, h),
                                interpolation=cv2.INTER_CUBIC), 0, 1)
        heat = cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_HOT)
        a = (np.clip(up * 1.3, 0, 1) ** 1.2)[..., None]
        img = (base * (1 - a) + heat * a).astype(np.uint8)
        meter(img, z, w, h, txt, ox, oy)
        return img

    def render_lens(self, i, w, h, txt, ox, oy):
        if i == 0:
            return self.lens_tiles(w, h)
        if i == 1:
            return self.lens_meaning(w, h, txt, ox, oy)
        if i == 2:
            return self.lens_find(w, h)
        return self.lens_surprise(w, h, txt, ox, oy)

    # -------------------------------------------------------------- layouts
    def grid(self, bar_text=None, size=(1440, 1080)):
        """The 2x2 explainer (4:3); a stats bar along the bottom when bar_text is given."""
        W, H = size
        G, BAR = 12, (46 if bar_text else 0)
        PW, PH = (W - 3 * G) // 2, (H - BAR - 3 * G) // 2
        canvas = np.full((H, W, 3), BG, np.uint8)
        txt = Text()
        spots = [(G, G), (2 * G + PW, G), (G, 2 * G + PH), (2 * G + PW, 2 * G + PH)]
        for i, (x, y) in enumerate(spots):
            canvas[y:y + PH, x:x + PW] = self.render_lens(i, PW, PH, txt, x, y)
            chip(canvas, txt, x, y, i + 1, LENSES[i][0], int(26 * H / 1080))
        if bar_text:
            txt.add((G + 6, H - BAR / 2), bar_text, 17, GRAY, anchor="lm")
        return txt.draw(canvas)

    def sparkline(self, img, x, y, w, h):
        cv2.rectangle(img, (x, y), (x + w, y + h), BT.bgr(BT.PANEL), -1)
        zs = list(self.z_hist)
        span = self.z_hist.maxlen
        pts = [(x + int((k + span - len(zs)) / span * w), y + h - int(np.clip(z / 16, 0, 1) * h))
               for k, z in enumerate(zs) if z is not None]
        thr = y + h - int(Z_WOW / 16 * h)
        cv2.line(img, (x, thr), (x + w, thr), BT.bgr(BT.LINE), 1)
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, COPPER, 2, cv2.LINE_AA)

    def dashboard(self, lens, rows, title="How a world model sees",
                  subtitle="Meta V-JEPA 2.1", footer=""):
        """One big lens and a side rail (16:9). rows: [(label, value)] for the numbers."""
        W, H, MW = 1920, 1080, 1440
        canvas = np.full((H, W, 3), BG, np.uint8)
        txt = Text()
        canvas[:, :MW] = self.render_lens(lens, MW, H, txt, 0, 0)
        chip(canvas, txt, 0, 0, lens + 1, LENSES[lens][0], 30)
        rx = MW + 28
        txt.add((rx, 44), title, 30, WHITE, True)
        txt.add((rx, 86), subtitle, 18, GRAY)
        y = 140
        for i, (name, desc) in enumerate(LENSES):
            active = i == lens
            if active:
                cv2.rectangle(canvas, (MW + 12, y - 10), (W - 12, y + 62), BT.bgr(BT.CARD), -1)
            txt.add((rx + 4, y + 2), str(i + 1), 26, COPPER if active else GRAY, True)
            txt.add((rx + 36, y + 2), name, 24, WHITE if active else GRAY, active)
            txt.add((rx + 36, y + 34), desc, 15, GRAY if active else DIM)
            y += 86
        # picked tile and how well it is matched now
        y += 16
        txt.add((rx, y), "Picked tile", 18, GRAY)
        side = 120
        canvas[y + 30:y + 30 + side, rx:rx + side] = self.q_tile[2]
        cv2.rectangle(canvas, (rx - 2, y + 28), (rx + side + 1, y + 31 + side), ACCENT, 2)
        txt.add((rx + side + 20, y + 58), f"best match {self.smax:.2f}", 20, WHITE)
        txt.add((rx + side + 20, y + 90), "found it" if self.found else "not in view", 18,
                OK if self.found else GRAY)
        # surprise over the last 6 s
        y += 30 + side + 40
        txt.add((rx, y), "Surprise, last 6 s", 18, GRAY)
        self.sparkline(canvas, rx, y + 30, W - rx - 28, 110)
        if self.z is not None:
            txt.add((W - 28, y), f"{self.z:+.1f}", 18, WHITE, anchor="ra")
        y += 30 + 110 + 44
        for k, (label, value) in enumerate(rows):
            txt.add((rx, y + 28 * k), label, 16, GRAY)
            txt.add((rx + 130, y + 28 * k), value, 16, WHITE)
        if footer:
            txt.add((rx, H - 40), footer, 15, DIM)
        return txt.draw(canvas)
