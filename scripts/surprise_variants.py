"""Cheaper surprise windows for the NPU (M5): does the vanish still beat the original's peak?

Same model and scoring as wm_extract.py's surprise section (V-JEPA 2 ViT-L, mask token 0,
L1 against layer-normed targets, mean over tiles), with the window made smaller:
  NF frames at --stride, of which the first 2*CTX are context; the rest are predicted.
  "ctx=tgt" runs the context pass with the target-encoder weights too (one weight set).

For each variant it writes cache/NAME_surprise-VARIANT.npz (the wm_extract format, so
surprise_curve.py can chart it) and prints the robust z of both clips against the
control's own windows (median and MAD, as surprise_curve.py does).

  venv/bin/python scripts/surprise_variants.py \
      [--variants nf16c6s2,nf8c3s2,nf8c3s2t,nf8c3s4] [--event 92] [--check-base 2]
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_common as wc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--clips", default="lounge_original:test-data/lounge-original.mp4,"
                                   "lounge_vanish:test-data/lounge-vanish.mp4")
ap.add_argument("--variants", default="nf8c3s2,nf8c3s2t,nf8c3s4")
ap.add_argument("--step", type=int, default=4)
ap.add_argument("--event", type=int, default=92, help="first frame without the person")
ap.add_argument("--check-base", type=int, default=0,
                help="recompute N windows of the cached baseline to prove this script matches it")
args = ap.parse_args()

S, TPT = 256, (256 // wc.PATCH) ** 2
dev = wc.device()
ctx_enc, tgt_enc, pred = wc.load_vjepa2_vitl(dev)


def parse(v):
    m = re.fullmatch(r"nf(\d+)c(\d+)s(\d+)(t?)", v)
    nf, ctx, stride, t = int(m[1]), int(m[2]), int(m[3]), bool(m[4])
    return nf, ctx, stride, t


@torch.no_grad()
def window_error(clip, nf, ctx, one_set):
    """clip [1, 3, NF, S, S] -> per-tile L1 [(NF/2-CTX)*256]."""
    ctx_idx = torch.arange(ctx * TPT, device=dev)[None]
    tgt_idx = torch.arange(ctx * TPT, nf // 2 * TPT, device=dev)[None]
    z = (tgt_enc if one_set else ctx_enc)(clip, masks=[ctx_idx])
    h = tgt_enc(clip)
    h = F.layer_norm(h, (h.size(-1),))[:, tgt_idx[0]]
    return (pred(z, [ctx_idx], [tgt_idx], mask_index=0) - h).abs().mean(-1)[0]


def load_clip(name, path):
    frames, fps = wc.read_clip(path)
    x0, y0, cw, ch = (int(v) for v in np.load(os.path.join(wc.CACHE, f"{name}_feat.npz"))["box"])
    crops = [f[y0:y0 + ch, x0:x0 + cw] for f in frames]
    return torch.stack([wc.to_tensor(c, S, S) for c in crops]), fps


clips = {n: load_clip(n, p) for n, p in (c.split(":") for c in args.clips.split(","))}
names = list(clips)


def run(name, nf, ctx, stride, one_set, ends=None):
    x, _ = clips[name]
    ends = ends if ends is not None else list(range((nf - 1) * stride, len(x), args.step))
    vals, maps, ms = [], [], []
    for e in ends:
        idx = [e - (nf - 1 - i) * stride for i in range(nf)]
        t0 = time.perf_counter()
        err = window_error(x[idx].permute(1, 0, 2, 3)[None].to(dev), nf, ctx, one_set)
        wc.sync(dev)
        ms.append((time.perf_counter() - t0) * 1000)
        m = err.reshape(nf // 2 - ctx, S // wc.PATCH, S // wc.PATCH).float().cpu().numpy()
        maps.append(m)
        vals.append(float(m.mean()))
    return np.array(ends), np.stack(maps), np.array(vals), np.array(ms)


if args.check_base:
    base = np.load(os.path.join(wc.CACHE, f"{names[1]}_surprise.npz"))
    ends = base["ends"][[int(np.argmax(base["vals"]))] + list(range(args.check_base - 1))]
    _, _, v, _ = run(names[1], 16, 6, 2, False, list(ends))
    ref = base["vals"][[list(base["ends"]).index(e) for e in ends]]
    print(f"check vs cached baseline ({names[1]}, ends {list(ends)}): "
          f"recomputed {np.round(v, 5)} cached {np.round(ref, 5)}")


def zscores(cv, iv):
    med = np.median(cv)
    mad = np.median(np.abs(cv - med)) * 1.4826 + 1e-9
    return (cv - med) / mad, (iv - med) / mad


def report(tag, nf, stride, res):
    (ce, _, cv, cms), (ie, _, iv, ims) = res[names[0]], res[names[1]]
    cz, iz = zscores(cv, iv)
    span = (nf - 1) * stride
    at = (ie >= args.event) & (ie < args.event + span)  # windows whose predicted part can hold the event
    k = int(np.argmax(np.where(at, iz, -np.inf)))
    print(f"{tag}: {names[0]} peak {cz.max():+.1f} sigma at frame {ce[int(cz.argmax())]}; "
          f"{names[1]} peak {iz.max():+.1f} at frame {ie[int(iz.argmax())]}, "
          f"at the event {iz[k]:+.1f} (window end {ie[k]}); windows {len(ce)}; "
          f"baseline L1 {np.median(cv):.4f}; Mac {dev} median {np.median(np.r_[cms[1:], ims[1:]]):.0f} ms/window",
          flush=True)


if os.path.exists(os.path.join(wc.CACHE, f"{names[0]}_surprise.npz")):
    res = {}
    for n in names:
        z = np.load(os.path.join(wc.CACHE, f"{n}_surprise.npz"))
        res[n] = (z["ends"], z["maps"], z["vals"], z["ms"])
    report("nf16c6s2 (cached baseline)", 16, 2, res)

for v in args.variants.split(","):
    nf, ctx, stride, one_set = parse(v)
    res = {}
    for n in names:
        res[n] = run(n, nf, ctx, stride, one_set)
        e, m, vals, ms = res[n]
        np.savez(os.path.join(wc.CACHE, f"{n}_surprise-{v}.npz"), ends=e, maps=m, vals=vals,
                 mask_index=0, stride=stride, nf=nf, ctx=ctx, ms=ms, one_set=one_set)
    report(v, nf, stride, res)
