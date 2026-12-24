"""Shared pieces of the Mac look test: model loading, video in, the maps, drawing helpers.

Models (facebookresearch/vjepa2, MIT, code in third_party/vjepa2):
  - V-JEPA 2.1 ViT-B/16, image mode: one embedding per 16x16 patch, for panels 1-3.
  - V-JEPA 2 ViT-L/16 encoder + predictor: predicts the embeddings of the next frames from
    the past ones; the prediction error is panel 4's "surprise".
Both are built from the repo's model code with the arguments of its hub entries
(src/hub/backbones.py), because the hub entries on main download from localhost.
"""
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "third_party", "vjepa2")
PYLIB = os.path.join(ROOT, "third_party", "pylib")
CKPT_21B = os.path.join(ROOT, "models", "vjepa2_1_vitb_dist_vitG_384.pt")
CKPT_2L = os.path.join(ROOT, "models", "vjepa2_vitl.pt")
CACHE = os.path.join(ROOT, "cache")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PATCH = 16


def _paths():
    for p in (PYLIB, REPO):
        if p not in sys.path:
            sys.path.insert(0, p)


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def _clean(sd):
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}


def load_vjepa21_vitb(dev):
    """V-JEPA 2.1 ViT-B/16 (80M), distilled from ViT-G; `ema_encoder` weights."""
    _paths()
    from app.vjepa_2_1.models import vision_transformer as vt

    enc = vt.vit_base(patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2,
                      use_sdpa=True, uniform_power=False, use_rope=True,
                      img_temporal_dim_size=1, interpolate_rope=True)
    state = torch.load(CKPT_21B, map_location="cpu", weights_only=True)
    enc.load_state_dict(_clean(state["ema_encoder"]), strict=True)
    return enc.eval().to(dev)


def load_vjepa2_vitl(dev):
    """V-JEPA 2 ViT-L/16 at 256 px: context encoder, target encoder and predictor."""
    _paths()
    from src.models import predictor as vp
    from src.models import vision_transformer as ve

    def encoder():
        return ve.vit_large(patch_size=16, img_size=(256, 256), num_frames=64, tubelet_size=2,
                            use_sdpa=True, uniform_power=False, use_rope=True)

    ctx, tgt = encoder(), encoder()
    pred = vp.vit_predictor(img_size=(256, 256), patch_size=16, use_mask_tokens=True,
                            embed_dim=ctx.embed_dim, predictor_embed_dim=384, out_embed_dim=None,
                            num_frames=64, tubelet_size=2, depth=12, num_heads=12,
                            num_mask_tokens=10, use_rope=True, uniform_power=False,
                            use_sdpa=True, use_silu=False, wide_silu=True)
    state = torch.load(CKPT_2L, map_location="cpu", weights_only=True)
    print("checkpoint keys:", [k for k in state if not k.startswith("opt")][:8])
    report = {}
    for name, mod, key in (("context", ctx, "encoder" if "encoder" in state else "target_encoder"),
                           ("target", tgt, "target_encoder"), ("predictor", pred, "predictor")):
        res = mod.load_state_dict(_clean(state[key]), strict=False)
        report[name] = (key, len(res.missing_keys), [k for k in res.unexpected_keys][:3])
    print("loaded:", report)
    del state
    return ctx.eval().to(dev), tgt.eval().to(dev), pred.eval().to(dev)


# ------------------------------------------------------------------------------ video in
_CASCADE = None


def face_center(frame):
    global _CASCADE
    if _CASCADE is None:
        _CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    side = max(40, int(0.08 * frame.shape[0]))
    det = _CASCADE.detectMultiScale(g, 1.1, 6, minSize=(side, side))
    if not len(det):
        return None
    x, y, w, h = max(det, key=lambda d: d[2] * d[3])
    return x + w / 2, y + h / 2


def read_clip(path, start=0, end=-1, cut=None):
    """Frames [start, end]; `cut=(a, b)` drops frames a..b to fake an impossible jump."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n - 1 if end < 0 else min(end, n - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for i in range(start, end + 1):
        ok, f = cap.read()
        if not ok:
            break
        if cut and cut[0] <= i <= cut[1]:
            continue
        frames.append(f)
    return frames, fps


def crop_43(frames, center_x=None):
    """A fixed 4:3 window over the whole clip (fixed framing)."""
    h0, w0 = frames[0].shape[:2]
    if w0 * 3 >= h0 * 4:
        cw = int(round(h0 * 4 / 3))
        if center_x is None:  # median face position over the clip, else the middle
            xs = [fc[0] for fc in (face_center(frames[i])
                                   for i in np.linspace(0, len(frames) - 1, 9).astype(int)) if fc]
            center_x = float(np.median(xs)) if xs else w0 / 2
        x0 = int(np.clip(center_x - cw / 2, 0, w0 - cw))
        return [f[:, x0:x0 + cw] for f in frames], (x0, 0, cw, h0)
    ch = int(round(w0 * 3 / 4))
    y0 = (h0 - ch) // 2
    return [f[y0:y0 + ch] for f in frames], (0, y0, w0, ch)


def to_tensor(bgr, w, h):
    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1))


# ------------------------------------------------------------------------------ maps
# The map helpers live in wm_draw (no torch there, so the board can use them too).
from wm_draw import fit_pca, guided_upsample, pca_colors, saturate, tint_with_detail, unit  # noqa: E402,F401


def query_vector(feats, t, qx, qy, k=1):
    """Mean of a (2k+1)^2 neighborhood of tiles around the picked one, normalized."""
    _, gh, gw, _ = feats.shape
    ys, xs = slice(max(0, qy - k), min(gh, qy + k + 1)), slice(max(0, qx - k), min(gw, qx + k + 1))
    v = unit(feats[t, ys, xs].astype(np.float32)).reshape(-1, feats.shape[-1]).mean(0)
    return v / (np.linalg.norm(v) + 1e-6)
