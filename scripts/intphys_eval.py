"""Does V-JEPA 2 find impossible physics surprising? Score the IntPhys 1 dev set (Mac, MPS).

IntPhys 1 (Riochet et al. 2018, CC BY 4.0, https://intphys.cognitive-ml.fr) renders each
scene four times: two possible and two impossible movies made from the same pixels, so only
the physics differs. Block O1 is object permanence (things vanish or appear), O2 shape
constancy, O3 continuity (teleports).

Surprise follows Garrido et al. 2025 (arXiv 2502.11831) with our panel-4 settings: a
16-frame window at stride 2 (7.5 fps), the first 12 frames are context, V-JEPA 2 ViT-L's
predictor guesses the embeddings of the last 4, and the L1 error against the target encoder
is the window's surprise. A movie's score is its peak (max) or average (mean) window.
A quadruplet counts as right when its two impossible movies together score higher than its
two possible ones; "pairs" counts all four possible-vs-impossible comparisons.

  venv/bin/python scripts/intphys_eval.py [--blocks O1,O2,O3] [--n 30] [--step 4]
      [--root test-data/intphys/dev]

Writes results/intphys/<block>.json (every window of every movie) and prints the accuracy.
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_common as wc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--blocks", default="O1")
ap.add_argument("--n", type=int, default=30, help="quadruplets per block")
ap.add_argument("--step", type=int, default=4, help="frames between windows")
ap.add_argument("--contexts", default="6", help="context lengths in tubelets of 8; several = take the minimum error per window (Garrido et al.)")
ap.add_argument("--tag", default="", help="suffix for the output files")
ap.add_argument("--root", default="test-data/intphys/dev")
args = ap.parse_args()

dev = wc.device()
ctx_enc, tgt_enc, pred = wc.load_vjepa2_vitl(dev)
S, NF, CTX, STRIDE, MASK = 256, 16, 6, 2, 0  # mask token 0: the only one the checkpoint trained
tpt = (S // wc.PATCH) ** 2
CONTEXTS = [int(c) for c in args.contexts.split(",")]
IDX = {c: (torch.arange(c * tpt, device=dev)[None], torch.arange(c * tpt, NF // 2 * tpt, device=dev)[None])
       for c in CONTEXTS}


@torch.no_grad()
def movie_surprise(folder):
    paths = sorted(glob.glob(os.path.join(folder, "scene", "scene_*.png")))
    clips = torch.stack([wc.to_tensor(cv2.imread(p), S, S) for p in paths])
    vals, ends = [], list(range((NF - 1) * STRIDE, len(paths), args.step))
    for e in ends:
        idx = [e - (NF - 1 - i) * STRIDE for i in range(NF)]
        clip = clips[idx].permute(1, 0, 2, 3)[None].to(dev)
        h_all = tgt_enc(clip)
        h_all = F.layer_norm(h_all, (h_all.size(-1),))
        errs = []
        for c in CONTEXTS:  # the least surprised reading over context lengths, as in the paper
            ci, ti = IDX[c]
            z = ctx_enc(clip, masks=[ci])
            p = pred(z, [ci], [ti], mask_index=MASK)
            errs.append(float((p - h_all[:, ti[0]]).abs().mean()))
        vals.append(min(errs))
    return ends, vals


os.makedirs(os.path.join(wc.ROOT, "results", "intphys"), exist_ok=True)
summary = {}
for block in args.blocks.split(","):
    out, t0 = [], time.time()
    for q in sorted(os.listdir(os.path.join(args.root, block)))[: args.n]:
        movies = []
        for m in ("1", "2", "3", "4"):
            f = os.path.join(args.root, block, q, m)
            possible = json.load(open(os.path.join(f, "status.json")))["header"]["is_possible"]
            ends, vals = movie_surprise(f)
            movies.append({"movie": m, "possible": possible, "ends": ends, "vals": vals})
        out.append({"quad": q, "movies": movies})
        print(f"{block}/{q}: " + "  ".join(
            f"{'P' if mv['possible'] else 'I'} max {max(mv['vals']):.4f}" for mv in movies),
            f"({time.time() - t0:.0f} s)", flush=True)
        json.dump(out, open(os.path.join(wc.ROOT, "results", "intphys", f"{block}{args.tag}.json"), "w"))
    res = {}
    for agg in ("max", "mean"):
        quad_ok, pair_ok, pairs = 0, 0, 0
        for rec in out:
            s = {mv["movie"]: (getattr(np, agg)(mv["vals"]), mv["possible"]) for mv in rec["movies"]}
            pos = [v for v, p in s.values() if p]
            imp = [v for v, p in s.values() if not p]
            quad_ok += sum(imp) > sum(pos)
            for a in pos:
                for b in imp:
                    pair_ok += b > a
                    pairs += 1
        res[agg] = {"quadruplets": f"{quad_ok}/{len(out)}", "quad_acc": quad_ok / len(out),
                    "pairs": f"{pair_ok}/{pairs}", "pair_acc": pair_ok / max(1, pairs)}
    summary[block + args.tag] = res
    print(block, json.dumps(res))
sp = os.path.join(wc.ROOT, "results", "intphys", "summary.json")
old = json.load(open(sp)) if os.path.exists(sp) else {}
old.update(summary)
json.dump(old, open(sp, "w"), indent=1)
