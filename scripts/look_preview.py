"""Look preview: what V-JEPA 2.1 (ViT-B/16, image mode) "sees" in a clip.

On the computer, PyTorch on MPS. The first sketch of the idea (2026-11-26), not the app. Panels:
  1. the frame cut into 16x16 patches (the tokens the model actually gets)
  2. PCA of the patch embeddings as color (one fit over the clip, so colors are stable)
  3. cosine similarity of every patch to one query patch, picked in frame 1
  4. the PCA colors blended over the camera image

Run from the project root (defaults point at third_party/ and models/):
  venv/bin/python scripts/look_preview.py --video CLIP.mp4 --out results/x.mp4 \
      [--start N --end M] [--mh 384 --mw 512] [--query face|x,y] [--layout grid|pair]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.path.join(ROOT, "third_party", "vjepa2"))
ap.add_argument("--pylib", default=os.path.join(ROOT, "third_party", "pylib"))
ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "vjepa2_1_vitb_dist_vitG_384.pt"))
ap.add_argument("--video", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--query", default="face")
ap.add_argument("--layout", default="grid")
ap.add_argument("--mh", type=int, default=384)
ap.add_argument("--mw", type=int, default=512)
ap.add_argument("--sim-lo", type=float, default=0.25)
args = ap.parse_args()

sys.path.insert(0, args.pylib)  # einops, timm, safetensors (pip --target, no deps)
sys.path.insert(0, args.repo)

from app.vjepa_2_1.models import vision_transformer as vit_encoder  # noqa: E402

# Same arguments as the repo's hub entry `vjepa2_1_vit_base_384` (src/hub/backbones.py).
# The hub entry itself downloads from http://localhost:8300 on main, so build it here and
# load the checkpoint fetched from dl.fbaipublicfiles.com (tensors only: weights_only=True).
encoder = vit_encoder.vit_base(
    patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True,
    uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
)
state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state["ema_encoder"].items()}
encoder.load_state_dict(sd, strict=True)
del state
dev = "mps" if torch.backends.mps.is_available() else "cpu"
encoder = encoder.eval().to(dev)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
GH, GW = args.mh // 16, args.mw // 16

# ---------------------------------------------------------------- frames + crop
cap = cv2.VideoCapture(args.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
end = n_total - 1 if args.end < 0 else args.end
cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
frames = []
for _ in range(args.start, end + 1):
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
H0, W0 = frames[0].shape[:2]
cw = min(W0, int(round(H0 * 4 / 3)))
cx = W0 // 2
face = None
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if args.query == "face" or args.layout == "grid":
    g = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    det = cascade.detectMultiScale(g, 1.1, 6, minSize=(80, 80))
    if len(det):
        x, y, w, h = max(det, key=lambda d: d[2] * d[3])
        face = (x + w / 2, y + h / 2)
        cx = int(face[0])
x0 = int(np.clip(cx - cw // 2, 0, W0 - cw))
crops = [f[:, x0:x0 + cw] for f in frames]
print(f"{len(crops)} frames {W0}x{H0} -> crop {cw}x{H0} at x0={x0}; model input {args.mw}x{args.mh} "
      f"= {GW}x{GH} patches; device {dev}")

# ---------------------------------------------------------------- embeddings
feats, t_ms = [], []
with torch.no_grad():
    for i, c in enumerate(crops):
        rgb = cv2.cvtColor(cv2.resize(c, (args.mw, args.mh), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)).to(dev)
        x = x[None, :, None]  # B, C, T=1, H, W: the 2.1 image tokenizer
        t0 = time.perf_counter()
        y = encoder(x)
        if dev == "mps":
            torch.mps.synchronize()
        t_ms.append((time.perf_counter() - t0) * 1000)
        y = y[0].float().cpu()
        assert y.shape[0] == GH * GW, y.shape
        feats.append(y.reshape(GH, GW, -1).numpy())
feats = np.stack(feats)  # T, GH, GW, D
print(f"encoder: {feats.shape}, median {np.median(t_ms[1:]):.1f} ms/frame on {dev}")

# ---------------------------------------------------------------- PCA, one fit per clip
fit = feats[:: max(1, len(feats) // 24)].reshape(-1, feats.shape[-1])
mu = fit.mean(0)
_, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
comp = vt[:3].T
proj_fit = (fit - mu) @ comp
lo, hi = np.percentile(proj_fit, 1, axis=0), np.percentile(proj_fit, 99, axis=0)


def pca_rgb(f):
    p = ((f.reshape(-1, f.shape[-1]) - mu) @ comp - lo) / (hi - lo)
    return (np.clip(p, 0, 1).reshape(GH, GW, 3) * 255).astype(np.uint8)  # already "BGR" order


# ---------------------------------------------------------------- similarity query
if args.query == "face" and face is not None:
    qx = int((face[0] - x0) / cw * GW)
    qy = int(face[1] / H0 * GH)
elif "," in args.query:
    fx, fy = (float(v) for v in args.query.split(","))
    qx, qy = int(fx * GW), int(fy * GH)
else:
    qx, qy = GW // 2, GH // 2
q = feats[0, qy, qx]
q = q / np.linalg.norm(q)
print(f"query patch ({qx},{qy})")


def sim_map(f):
    fn = f / np.linalg.norm(f, axis=-1, keepdims=True)
    return fn @ q  # GH, GW in [-1, 1]


# ---------------------------------------------------------------- render
BG, WHITE = (18, 18, 18), (245, 245, 245)
G = 12
if args.layout == "grid":
    W, H = 1440, 1080
    PW, PH = (W - 3 * G) // 2, (H - 3 * G) // 2
else:
    W, H = 1440, 552
    PW, PH = (W - 3 * G) // 2, H - 2 * G


def chip(img, n, text):
    font, s, th = cv2.FONT_HERSHEY_DUPLEX, 0.72, 1
    label = f"{n}  {text}"
    (tw, tht), _ = cv2.getTextSize(label, font, s, th)
    cv2.rectangle(img, (10, 10), (10 + tw + 20, 10 + tht + 18), (30, 30, 30), -1)
    cv2.putText(img, str(n), (20, 10 + tht + 8), font, s, (0, 165, 255), th, cv2.LINE_AA)
    (nw, _), _ = cv2.getTextSize(f"{n}  ", font, s, th)
    cv2.putText(img, text, (20 + nw, 10 + tht + 8), font, s, WHITE, th, cv2.LINE_AA)


def panel_grid(c):
    p = cv2.resize(c, (PW, PH), interpolation=cv2.INTER_AREA)
    ov = p.copy()
    for i in range(1, GW):
        x = int(i * PW / GW)
        cv2.line(ov, (x, 0), (x, PH), (235, 235, 235), 1, cv2.LINE_AA)
    for j in range(1, GH):
        y = int(j * PH / GH)
        cv2.line(ov, (0, y), (PW, y), (235, 235, 235), 1, cv2.LINE_AA)
    p = cv2.addWeighted(ov, 0.35, p, 0.65, 0)
    x1, y1 = int(qx * PW / GW), int(qy * PH / GH)
    cv2.rectangle(p, (x1, y1), (int((qx + 1) * PW / GW), int((qy + 1) * PH / GH)), (0, 165, 255), 2)
    return p


def panel_pca(f):
    return cv2.resize(pca_rgb(f), (PW, PH), interpolation=cv2.INTER_CUBIC)


def panel_sim(c, f, t=0):
    gray = cv2.cvtColor(cv2.resize(c, (PW, PH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor((gray * 0.35).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    s = np.clip((sim_map(f) - args.sim_lo) / (0.85 - args.sim_lo), 0, 1)
    s_up = cv2.resize(s.astype(np.float32), (PW, PH), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap((np.clip(s_up, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = np.clip(s_up, 0, 1)[..., None] ** 0.8
    p = (base * (1 - a) + heat * a).astype(np.uint8)
    if t < int(fps):  # mark the picked tile during the first second only
        cv2.rectangle(p, (int(qx * PW / GW), int(qy * PH / GH)),
                      (int((qx + 1) * PW / GW), int((qy + 1) * PH / GH)), (0, 165, 255), 2)
    return p


def panel_blend(c, f):
    cam = cv2.resize(c, (PW, PH), interpolation=cv2.INTER_AREA)
    return cv2.addWeighted(panel_pca(f), 0.6, cam, 0.4, 0)


writer = None
for fourcc in ("avc1", "mp4v"):
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*fourcc), fps, (W, H))
    if writer.isOpened():
        print("codec", fourcc)
        break
stills = {0, len(crops) // 2, len(crops) - 1}
for t, (c, f) in enumerate(zip(crops, feats)):
    canvas = np.full((H, W, 3), BG, np.uint8)
    if args.layout == "grid":
        tiles = [(panel_grid(c), 1, f"The model sees {GW}x{GH} tiles"),
                 (panel_pca(f), 2, "Meaning map (no labels given)"),
                 (panel_sim(c, f, t), 3, "Where is the face from frame 1?"),
                 (panel_blend(c, f), 4, "Meaning painted on the video")]
        spots = [(G, G), (2 * G + PW, G), (G, 2 * G + PH), (2 * G + PW, 2 * G + PH)]
    else:
        tiles = [(cv2.resize(c, (PW, PH), interpolation=cv2.INTER_AREA), 1, "Camera"),
                 (panel_pca(f), 2, "V-JEPA 2.1 meaning map")]
        spots = [(G, G), (2 * G + PW, G)]
    for (img, n, text), (x, y) in zip(tiles, spots):
        chip(img, n, text)
        canvas[y:y + PH, x:x + PW] = img
    writer.write(canvas)
    if t in stills:
        cv2.imwrite(os.path.splitext(args.out)[0] + f"_{t:03d}.jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
writer.release()
print("wrote", args.out)
