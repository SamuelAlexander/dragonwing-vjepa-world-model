"""Export panel 4's surprise model (V-JEPA 2 ViT-L/16, 256 px) to float TFLite for the
IQ-9075 NPU via AI Hub. Two graphs per window size, same static rewrite as export_vitb.py:

  ctxpred  frames [2*CTX, 256, 256, 3] float32 BGR 0..255 (the window's first 2*CTX frames,
           oldest first: cv2 crops resized to 256x256 with INTER_AREA, .astype(float32))
           -> pred [1, P*256, 1024]: the predictor's guess for the last P tubelets.
           Context encoder (`encoder` weights, or `target_encoder` with --one-set) + predictor,
           with the context/target masks baked in (context = the first CTX tubelets).
  target   frames [NF, 256, 256, 3] (the whole window, same layout)
           -> target [1, P*256, 1024]: the target encoder's features of the last P tubelets,
           layer-normed (no affine) as in training.
  The host computes surprise = mean(|pred - target|, -1) -> P x 16 x 16 tiles
  (token index = tubelet*256 + row*16 + col).

Rewrite: the tubelet embed (Conv3d 2x16x16) becomes one Conv2d over single frames with both
temporal slices' kernels as 2048 output channels; a reshape pairs frames 2t and 2t+1 and two
contiguous channel slices are added. BGR->RGB and ImageNet mean/std are folded into it. RoPE
(V-JEPA 2: integer 3D positions, frequencies tiled, not interleaved) is precomputed per
token; "rotate half" is folded into extra qkv rows; attention is matmul + softmax. All
tensors are <= 4D, nothing dynamic.

  venv/bin/python scripts/export_surprise.py verify  --nf 8 --ctx 3
  venv/bin/python scripts/export_surprise.py compile --nf 8 --ctx 3 --graph ctxpred
  venv/bin/python scripts/export_surprise.py check   --nf 8 --ctx 3 --graph ctxpred --compile-job <id>
`compile` uploads, records the job id in results/export/surprise-<variant>-<graph>-compile.json
and exits (no model is held in memory while AI Hub works). `check` downloads the .tflite, runs a
farm profile and inference and diffs them; --profile-job/--inference-job reuse finished jobs.
Run `check` for both graphs: the second one also diffs the surprise map itself.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_common as wm  # noqa: E402
from export_vitb import Block, diff  # noqa: E402

OUT = os.path.join(wm.ROOT, "results", "export")
S, G = 256, 16           # input side, tokens per side
TPT = G * G              # tokens per tubelet
VIDEO = os.path.join(wm.ROOT, "test-data", "lounge-vanish.mp4")
BOX = (240, 0, 1440, 1080)  # the lounge crop used by the look test (cache/lounge_*_feat.npz)


def rope_tables(n_tok, head_dim):
    """cos/sin [n_tok, head_dim] as V-JEPA 2's RoPEAttention: depth, height, width parts of
    2*((hd//3)//2) dims each, integer positions, frequencies tiled (`.repeat(..., 2)`), the
    leftover dims unrotated."""
    part = int(2 * ((head_dim // 3) // 2))
    ids = np.arange(n_tok)
    pos = (ids // TPT, (ids % TPT) // G, ids % G)
    omega = 1.0 / 10000 ** (np.arange(part // 2) / (part / 2.0))
    cos, sin = np.ones((n_tok, head_dim)), np.zeros((n_tok, head_dim))
    for i, p in enumerate(pos):
        f = np.tile(p[:, None].astype(np.float64) * omega[None, :], (1, 2))
        cos[:, i * part:(i + 1) * part] = np.cos(f)
        sin[:, i * part:(i + 1) * part] = np.sin(f)
    return cos, sin


class TubeletEmbed(nn.Module):
    """[T, S, S, 3] BGR 0..255 -> [1, T/2*256, C], the same as PatchEmbed3D on normalized RGB."""

    def __init__(self, conv3):
        super().__init__()
        w = conv3.weight.data  # [C, 3(RGB), 2, 16, 16]
        C = w.shape[0]
        mean, std = torch.tensor(wm.MEAN), torch.tensor(wm.STD)
        ws = [w[:, :, k] / (255.0 * std)[None, :, None, None] for k in range(2)]
        bias = conv3.bias.data - (w * (mean / std)[None, :, None, None, None]).sum((1, 2, 3, 4))
        self.conv = nn.Conv2d(3, 2 * C, 16, 16)
        self.conv.weight.data.copy_(torch.cat(ws).flip(1))  # BGR channel order
        self.conv.bias.data.copy_(torch.cat([bias, torch.zeros(C)]))
        self.C = C

    def forward(self, frames):
        T, C = frames.shape[0], self.C
        y = self.conv(frames.permute(0, 3, 1, 2))          # [T, 2C, 16, 16]
        y = y.reshape(1, T // 2, 4 * C, TPT)               # tubelet t: [frame 2t | frame 2t+1]
        y = y[:, :, 0:C] + y[:, :, 3 * C:4 * C]            # k=0 kernel on 2t, k=1 on 2t+1
        return y.permute(0, 1, 3, 2).reshape(1, (T // 2) * TPT, C)


class Encoder(nn.Module):
    def __init__(self, enc, n_frames):
        super().__init__()
        self.embed = TubeletEmbed(enc.patch_embed.proj)
        cos, sin = rope_tables(n_frames // 2 * TPT, enc.embed_dim // enc.num_heads)
        self.blocks = nn.ModuleList(Block(b, cos, sin, enc.num_heads) for b in enc.blocks)
        self.norm = enc.norm

    def forward(self, frames):
        x = self.embed(frames)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class Predictor(nn.Module):
    """Context features [1, CTX*256, 1024] -> predicted features of tubelets CTX..NF/2-1."""

    def __init__(self, pred, ctx, n_tub, mask_index=0):
        super().__init__()
        self.embed = pred.predictor_embed
        self.n_ctx = ctx * TPT
        mt = pred.mask_tokens[mask_index].data  # [1, 1, 384]
        self.register_buffer("mask", mt.repeat(1, (n_tub - ctx) * TPT, 1).clone())
        nh = pred.predictor_blocks[0].attn.num_heads
        cos, sin = rope_tables(n_tub * TPT, mt.shape[-1] // nh)
        self.blocks = nn.ModuleList(Block(b, cos, sin, nh) for b in pred.predictor_blocks)
        self.norm, self.proj = pred.predictor_norm, pred.predictor_proj

    def forward(self, z):
        x = torch.cat([self.embed(z), self.mask], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.proj(self.norm(x)[:, self.n_ctx:])


class CtxPred(nn.Module):
    def __init__(self, enc, pred, nf, ctx):
        super().__init__()
        self.enc = Encoder(enc, 2 * ctx)
        self.pred = Predictor(pred, ctx, nf // 2)

    def forward(self, frames):
        return self.pred(self.enc(frames))


class Target(nn.Module):
    def __init__(self, enc, nf, ctx):
        super().__init__()
        self.enc = Encoder(enc, nf)
        self.n_ctx = ctx * TPT

    def forward(self, frames):
        h = self.enc(frames)
        return F.layer_norm(h, (h.shape[-1],))[:, self.n_ctx:]


# ------------------------------------------------------------------------------ data
def test_window(nf, stride, end):
    """A real window from the lounge vanish clip: [NF, 256, 256, 3] float32 BGR 0..255."""
    import cv2
    frames, _ = wm.read_clip(VIDEO, end - (nf - 1) * stride, end)
    x0, y0, cw, ch = BOX
    out = [cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (S, S), interpolation=cv2.INTER_AREA)
           for f in frames[::stride]]
    assert len(out) == nf
    return np.stack(out).astype(np.float32)


def tag(a):
    return f"nf{a.nf}c{a.ctx}s{a.stride}" + ("t" if a.one_set else "")


def build(a, graph):
    ctx_enc, tgt_enc, pred = wm.load_vjepa2_vitl("cpu")
    if graph == "ctxpred":
        return CtxPred(tgt_enc if a.one_set else ctx_enc, pred, a.nf, a.ctx).eval()
    return Target(tgt_enc, a.nf, a.ctx).eval()


def cmd_verify(a):
    ctx_enc, tgt_enc, pred = wm.load_vjepa2_vitl("cpu")
    win = test_window(a.nf, a.stride, a.end)
    import cv2
    clip = torch.stack([wm.to_tensor(f.astype(np.uint8), S, S) for f in win]).permute(1, 0, 2, 3)[None]
    ctx_idx = torch.arange(a.ctx * TPT)[None]
    tgt_idx = torch.arange(a.ctx * TPT, a.nf // 2 * TPT)[None]
    ce = tgt_enc if a.one_set else ctx_enc
    with torch.no_grad():  # the original PyTorch path (wm_extract.py / surprise_variants.py)
        z = ce(clip, masks=[ctx_idx])
        p_ref = pred(z, [ctx_idx], [tgt_idx], mask_index=0)
        h = tgt_enc(clip)
        t_ref = F.layer_norm(h, (h.size(-1),))[:, tgt_idx[0]]
        cp, tg = CtxPred(ce, pred, a.nf, a.ctx).eval(), Target(tgt_enc, a.nf, a.ctx).eval()
        x = torch.from_numpy(win)
        p_out = cp(x[:2 * a.ctx])
        t_out = tg(x)
        p_tr = torch.jit.trace(cp, x[:2 * a.ctx])(x[:2 * a.ctx])
        t_tr = torch.jit.trace(tg, x)(x)
    s_ref = (p_ref - t_ref).abs().mean(-1)[0].numpy()
    s_out = (p_out - t_out).abs().mean(-1)[0].numpy()
    r = {"variant": tag(a), "window_end": a.end,
         "ctxpred": {"shape": list(p_out.shape), "wrapper_vs_pytorch": diff(p_ref.numpy(), p_out.numpy()),
                     "traced_vs_pytorch": diff(p_ref.numpy(), p_tr.numpy())},
         "target": {"shape": list(t_out.shape), "wrapper_vs_pytorch": diff(t_ref.numpy(), t_out.numpy()),
                    "traced_vs_pytorch": diff(t_ref.numpy(), t_tr.numpy())},
         "surprise_mean": {"pytorch": float(s_ref.mean()), "wrapper": float(s_out.mean()),
                           "max_abs_tile": float(np.abs(s_ref - s_out).max())}}
    print(json.dumps(r, indent=1))
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, f"surprise-{tag(a)}-window.npy"), win)
    np.save(os.path.join(OUT, f"surprise-{tag(a)}-ref-ctxpred.npy"), p_ref.numpy())
    np.save(os.path.join(OUT, f"surprise-{tag(a)}-ref-target.npy"), t_ref.numpy())
    with open(os.path.join(OUT, f"surprise-{tag(a)}-verify.json"), "w") as f:
        json.dump(r, f, indent=1)
    cv2.imwrite(os.path.join(OUT, f"surprise-{tag(a)}-window-last.png"), win[-1].astype(np.uint8))


def frames_for(a, graph):
    win = np.load(os.path.join(OUT, f"surprise-{tag(a)}-window.npy"))
    return win[:2 * a.ctx] if graph == "ctxpred" else win


def cmd_compile(a):
    import qai_hub as hub
    wrap = build(a, a.graph)
    x = frames_for(a, a.graph)
    traced = torch.jit.trace(wrap, torch.from_numpy(x))
    dev = hub.Device(attributes="chipset:qualcomm-qcs9075")
    job = hub.submit_compile_job(model=traced, device=dev, name=f"vjepa2-vitl-{a.graph}-{tag(a)}",
                                 input_specs={"frames": (tuple(x.shape), "float32")},
                                 options=f"--target_runtime {a.runtime} " + a.options)
    print("compile job", job.job_id, flush=True)
    rec = os.path.join(OUT, f"surprise-{tag(a)}-{a.graph}-compile.json")
    with open(rec, "w") as f:  # submit and exit: `check --compile-job ID` fetches the result later
        json.dump({"variant": tag(a), "graph": a.graph, "runtime": a.runtime,
                   "options": a.options, "compile_job": job.job_id}, f, indent=1)
    print("wrote", rec)


def cmd_check(a):
    """Download, farm profile + inference on the lounge window, diff against PyTorch."""
    import qai_hub as hub
    dev = hub.Device(attributes="chipset:qualcomm-qcs9075")
    cj = hub.get_job(a.compile_job)
    st = cj.get_status()
    if not st.finished:
        sys.exit(f"compile job {a.compile_job} still {st.code}; run check again later")
    model = cj.get_target_model()
    assert model is not None, cj.get_status()
    ext = {"tflite": "tflite", "qnn_dlc": "dlc", "qnn_context_binary": "bin"}[a.runtime]
    name = f"vjepa2_vitl_{a.graph}_{tag(a)}_float.{ext}"
    path = os.path.join(wm.ROOT, "models", name)
    if not os.path.exists(path):
        model.download(path)
    print("downloaded", path, os.path.getsize(path) // 2**20, "MB", flush=True)
    x = frames_for(a, a.graph)
    # --profile-job / --inference-job reuse finished farm jobs (e.g. to retry only a failed one)
    pj = (hub.get_job(a.profile_job) if a.profile_job else
          hub.submit_profile_job(model=model, device=dev, name=f"vjepa2-vitl-{a.graph}-{tag(a)}"))
    ij = (hub.get_job(a.inference_job) if a.inference_job else
          hub.submit_inference_job(model=model, device=dev, name=f"vjepa2-vitl-{a.graph}-{tag(a)}",
                                   inputs={"frames": [x]}))
    print("profile job", pj.job_id, "inference job", ij.job_id, flush=True)
    prof = pj.download_profile()
    with open(os.path.join(OUT, f"surprise-{tag(a)}-{a.graph}-profile.json"), "w") as f:
        json.dump(prof, f, indent=1)
    out = ij.download_output_data()
    if out is None:
        sys.exit(f"inference job {ij.job_id} failed: {ij.get_status().message}; "
                 f"retry with --profile-job {pj.job_id}")
    y = np.asarray(list(out.values())[0][0])
    np.save(os.path.join(OUT, f"surprise-{tag(a)}-farm-{a.graph}.npy"), y)
    ref = np.load(os.path.join(OUT, f"surprise-{tag(a)}-ref-{a.graph}.npy"))
    s = prof["execution_summary"]
    units = {}
    for layer in prof.get("execution_detail", []):
        units[layer.get("compute_unit")] = units.get(layer.get("compute_unit"), 0) + 1
    r = {"variant": tag(a), "graph": a.graph, "runtime": a.runtime, "file": path,
         "file_mb": os.path.getsize(path) / 2**20, "compile_job": a.compile_job,
         "profile_job": pj.job_id, "inference_job": ij.job_id,
         "farm_ms": s["estimated_inference_time"] / 1000,
         "peak_mem_mb": s.get("estimated_inference_peak_memory", 0) / 2**20,
         "layers_by_unit": units, "out_shape": list(y.shape), "farm_vs_pytorch": diff(ref, y)}
    other = os.path.join(OUT, f"surprise-{tag(a)}-farm-{'target' if a.graph == 'ctxpred' else 'ctxpred'}.npy")
    if os.path.exists(other):  # both graphs done on the farm: the surprise itself
        p, t = (y, np.load(other)) if a.graph == "ctxpred" else (np.load(other), y)
        pr = np.load(os.path.join(OUT, f"surprise-{tag(a)}-ref-ctxpred.npy"))
        tr = np.load(os.path.join(OUT, f"surprise-{tag(a)}-ref-target.npy"))
        sf, sr = np.abs(p - t).mean(-1).ravel(), np.abs(pr - tr).mean(-1).ravel()
        r["surprise_farm_vs_pytorch"] = {"mean_farm": float(sf.mean()), "mean_pytorch": float(sr.mean()),
                                         "max_abs_tile": float(np.abs(sf - sr).max()),
                                         "corr_tiles": float(np.corrcoef(sf, sr)[0, 1])}
    print(json.dumps(r, indent=1))
    with open(os.path.join(OUT, f"surprise-{tag(a)}-{a.graph}-summary.json"), "w") as f:
        json.dump(r, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["verify", "compile", "check"])
    p.add_argument("--nf", type=int, default=8)
    p.add_argument("--ctx", type=int, default=3)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--one-set", action="store_true", help="target-encoder weights for the context too")
    p.add_argument("--end", type=int, default=98, help="last frame of the test window (lounge vanish)")
    p.add_argument("--graph", choices=["ctxpred", "target"], default="ctxpred")
    p.add_argument("--runtime", default="tflite", choices=["tflite", "qnn_dlc", "qnn_context_binary"])
    p.add_argument("--options", default="")
    p.add_argument("--compile-job")
    p.add_argument("--profile-job")
    p.add_argument("--inference-job")
    a = p.parse_args()
    {"verify": cmd_verify, "compile": cmd_compile, "check": cmd_check}[a.cmd](a)
