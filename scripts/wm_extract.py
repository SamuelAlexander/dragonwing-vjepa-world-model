"""Compute and cache what the look-test renderer needs for one clip (Mac, PyTorch on MPS).

  features  V-JEPA 2.1 ViT-B patch embeddings for every frame      -> cache/NAME_feat.npz
  surprise  V-JEPA 2 ViT-L: from the past 12 frames, predict the    -> cache/NAME_surprise.npz
            embeddings of the next 4; the per-tile prediction error
            is the surprise (sliding window, every --step frames)

Run from the project root:
  venv/bin/python scripts/wm_extract.py NAME VIDEO [--start N --end M]
      [--cut A,B] [--cx X] [--mw 512 --mh 384] [--stride 2 --step 4] [--no-surprise] [--no-features]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_common as wc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("video")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--cut", default="", help="A,B: drop source frames A..B (a fake impossible jump)")
ap.add_argument("--cx", type=float, default=-1, help="crop center x in source pixels (default: median face)")
ap.add_argument("--mw", type=int, default=512)
ap.add_argument("--mh", type=int, default=384)
ap.add_argument("--stride", type=int, default=2, help="frame stride inside a surprise window")
ap.add_argument("--step", type=int, default=4, help="frames between surprise windows")
ap.add_argument("--no-surprise", action="store_true")
ap.add_argument("--no-features", action="store_true")
args = ap.parse_args()

os.makedirs(wc.CACHE, exist_ok=True)
cut = tuple(int(v) for v in args.cut.split(",")) if args.cut else None
frames, fps = wc.read_clip(args.video, args.start, args.end, cut)
feat_path = os.path.join(wc.CACHE, f"{args.name}_feat.npz")
if args.no_features and os.path.exists(feat_path):  # keep the framing the features used
    x0, y0, cw, ch = (int(v) for v in np.load(feat_path)["box"])
    crops, box = [f[y0:y0 + ch, x0:x0 + cw] for f in frames], (x0, y0, cw, ch)
else:
    crops, box = wc.crop_43(frames, None if args.cx < 0 else args.cx)
dev = wc.device()
print(f"{args.name}: {len(crops)} frames at {fps:.2f} fps, crop {box}, device {dev}")

# ------------------------------------------------------------------ V-JEPA 2.1 features
if not args.no_features:
    enc = wc.load_vjepa21_vitb(dev)
    gh, gw = args.mh // wc.PATCH, args.mw // wc.PATCH
    feats, ms = [], []
    with torch.no_grad():
        for c in crops:
            x = wc.to_tensor(c, args.mw, args.mh)[None, :, None].to(dev)  # B, C, T=1, H, W
            t0 = time.perf_counter()
            y = enc(x)
            wc.sync(dev)
            ms.append((time.perf_counter() - t0) * 1000)
            feats.append(y[0].float().cpu().numpy().reshape(gh, gw, -1).astype(np.float16))
    np.savez(os.path.join(wc.CACHE, f"{args.name}_feat.npz"), feats=np.stack(feats), fps=fps,
             box=np.array(box), ms=np.array(ms))
    print(f"features {np.stack(feats).shape}: median {np.median(ms[1:]):.1f} ms/frame (Mac {dev})")
    del enc
    if dev == "mps":
        torch.mps.empty_cache()

# ------------------------------------------------------------------ V-JEPA 2 surprise
if not args.no_surprise:
    if not os.path.exists(wc.CKPT_2L):
        sys.exit(f"missing {wc.CKPT_2L}")
    ctx_enc, tgt_enc, pred = wc.load_vjepa2_vitl(dev)
    S, NF, CTX = 256, 16, 6  # 16 frames = 8 tubelets of 2; the first 6 are context
    tpt = (S // wc.PATCH) ** 2
    clips = torch.stack([wc.to_tensor(c, S, S) for c in crops])  # N, 3, S, S (squashed 4:3)
    ctx_idx = torch.arange(CTX * tpt, device=dev)[None]
    tgt_idx = torch.arange(CTX * tpt, NF // 2 * tpt, device=dev)[None]
    ends = list(range((NF - 1) * args.stride, len(crops), args.step))
    if not ends:
        sys.exit("clip too short for one surprise window")

    def window(e):
        idx = [e - (NF - 1 - i) * args.stride for i in range(NF)]
        return clips[idx].permute(1, 0, 2, 3)[None].to(dev)  # 1, 3, T, H, W

    @torch.no_grad()
    def errors(clip, mask_ids):
        z = ctx_enc(clip, masks=[ctx_idx])                     # context tokens only
        h = tgt_enc(clip)
        h = F.layer_norm(h, (h.size(-1),))[:, tgt_idx[0]]      # targets, as in training
        return {m: (pred(z, [ctx_idx], [tgt_idx], mask_index=m) - h).abs().mean(-1)[0]
                for m in mask_ids}

    probe = ends[:: max(1, len(ends) // 6)][:6]
    score = np.zeros(10)
    for e in probe:
        for m, err in errors(window(e), range(10)).items():
            score[m] += err.mean().item() / len(probe)
    mi = int(np.argmin(score))
    print("mean L1 by mask token:", np.round(score, 4), "-> mask_index", mi)

    maps, vals, ms = [], [], []
    for e in ends:
        t0 = time.perf_counter()
        err = errors(window(e), [mi])[mi]
        wc.sync(dev)
        ms.append((time.perf_counter() - t0) * 1000)
        m = err.reshape(NF // 2 - CTX, S // wc.PATCH, S // wc.PATCH).float().cpu().numpy()
        maps.append(m)
        vals.append(float(m.mean()))
    np.savez(os.path.join(wc.CACHE, f"{args.name}_surprise.npz"), ends=np.array(ends),
             maps=np.stack(maps), vals=np.array(vals), mask_index=mi, stride=args.stride,
             nf=NF, ctx=CTX, ms=np.array(ms))
    v = np.array(vals)
    print(f"surprise: {len(ends)} windows, median {np.median(ms[1:]):.0f} ms/window (Mac {dev}); "
          f"L1 median {np.median(v):.4f}, max {v.max():.4f} at frame {ends[int(v.argmax())]}")
