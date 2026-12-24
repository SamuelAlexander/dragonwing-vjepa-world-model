"""Export V-JEPA 2.1 ViT-B/16 (image mode) to a float TFLite for the IQ-9075 NPU via AI Hub.

The wrapper is a static re-statement of the encoder that QNN can take:
  - input [1, H, W, 3] float32, BGR, 0..255 (a cv2 frame resized to WxH, .astype(float32));
    BGR->RGB and the ImageNet mean/std are folded into the patch-embed weights;
  - the 3D patch embed (Conv3d, tubelet 1) becomes a Conv2d;
  - RoPE is precomputed for the fixed grid (cos/sin tables as constants) and the
    pair-swap "rotate half" is folded into extra rows of the qkv projection, so the
    graph has no 5D tensors, no strided slicing, no complex numbers, no dynamic shapes;
  - attention is plain matmul + softmax (no SDPA op); the 1/sqrt(d) scale is folded into q.
Output [1, H/16*W/16, 768]: the same final-norm features as the original forward().

  venv/bin/python scripts/export_vitb.py verify --size 512x384
  venv/bin/python scripts/export_vitb.py compile --size 512x384
  venv/bin/python scripts/export_vitb.py check --size 512x384 --compile-job <id>
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_common as wm  # noqa: E402

OUT = os.path.join(wm.ROOT, "results", "export")
FRAME_VIDEO = "test-data/lounge-original.mp4"
FRAME_INDEX = 100
ARGS = None  # set in __main__


def rope_tables(Hp, Wp, head_dim=64, pretrained_grid=16):
    """cos/sin per token for one head, as V-JEPA 2.1 RoPEAttention computes them in image
    mode (T=1, so the depth part has position 0 and is the identity)."""
    part = int(2 * ((head_dim // 3) // 2))  # 20
    ids = np.arange(Hp * Wp)
    h = (ids // Wp).astype(np.float64) * (pretrained_grid - 1) / (Hp - 1)
    w = (ids % Wp).astype(np.float64) * (pretrained_grid - 1) / (Wp - 1)
    omega = 1.0 / 10000 ** (np.arange(part // 2) / (part / 2.0))
    cos = np.ones((Hp * Wp, head_dim))
    sin = np.zeros((Hp * Wp, head_dim))
    for start, pos in ((part, h), (2 * part, w)):
        f = np.repeat(pos[:, None] * omega[None, :], 2, axis=1)  # repeat_interleave(2)
        cos[:, start:start + part] = np.cos(f)
        sin[:, start:start + part] = np.sin(f)
    return cos, sin


def swap_rows(wt, num_heads, head_dim):
    """Rows of a [heads*head_dim, ...] projection so that out[2i] = -q[2i+1], out[2i+1] = q[2i]."""
    w = wt.reshape(num_heads, head_dim // 2, 2, *wt.shape[1:])
    return torch.stack((-w[:, :, 1], w[:, :, 0]), dim=2).reshape(wt.shape)


class Block(nn.Module):
    def __init__(self, blk, cos, sin, num_heads):
        super().__init__()
        C = blk.norm1.normalized_shape[0]
        hd = C // num_heads
        self.C, self.nh, self.hd = C, num_heads, hd
        self.norm1, self.norm2 = blk.norm1, blk.norm2
        Wqkv, bqkv = blk.attn.qkv.weight.data, blk.attn.qkv.bias.data
        Wq, Wk, Wv = Wqkv[:C], Wqkv[C:2 * C], Wqkv[2 * C:]
        bq, bk, bv = bqkv[:C], bqkv[C:2 * C], bqkv[2 * C:]
        s = hd ** -0.5
        W = torch.cat([Wq * s, swap_rows(Wq, num_heads, hd) * s, Wk, swap_rows(Wk, num_heads, hd), Wv])
        b = torch.cat([bq * s, swap_rows(bq, num_heads, hd) * s, bk, swap_rows(bk, num_heads, hd), bv])
        self.qkv = nn.Linear(C, 5 * C)
        self.qkv.weight.data.copy_(W)
        self.qkv.bias.data.copy_(b)
        self.register_buffer("cos", torch.from_numpy(np.tile(cos, (1, num_heads))).float()[None])
        self.register_buffer("sin", torch.from_numpy(np.tile(sin, (1, num_heads))).float()[None])
        self.proj = blk.attn.proj
        self.mlp = blk.mlp

    def forward(self, x):
        N, C, nh, hd = x.shape[1], self.C, self.nh, self.hd
        y = self.qkv(self.norm1(x))
        q = y[..., 0:C] * self.cos + y[..., C:2 * C] * self.sin
        k = y[..., 2 * C:3 * C] * self.cos + y[..., 3 * C:4 * C] * self.sin
        v = y[..., 4 * C:]
        q = q.reshape(1, N, nh, hd).permute(0, 2, 1, 3)   # [1, nh, N, hd]
        k = k.reshape(1, N, nh, hd).permute(0, 2, 3, 1)   # [1, nh, hd, N]
        v = v.reshape(1, N, nh, hd).permute(0, 2, 1, 3)
        a = torch.softmax(torch.matmul(q, k), dim=-1)
        o = torch.matmul(a, v).permute(0, 2, 1, 3).reshape(1, N, C)
        x = x + self.proj(o)
        return x + self.mlp(self.norm2(x))


class VitbImage(nn.Module):
    """[1, H, W, 3] BGR 0..255 float32 -> [1, (H/16)*(W/16), 768]."""

    def __init__(self, enc, W, H):
        super().__init__()
        Hp, Wp = H // 16, W // 16
        conv3 = enc.patch_embed_img.proj  # Conv3d(3, 768, (1,16,16))
        w = conv3.weight.data[:, :, 0].clone()  # [768, 3(RGB), 16, 16]
        mean = torch.tensor(wm.MEAN)
        std = torch.tensor(wm.STD)
        # x_rgb_norm = (x_bgr[..., ::-1] / 255 - mean) / std
        w_rgb = w / (255.0 * std)[None, :, None, None]
        bias = conv3.bias.data - (w * (mean / std)[None, :, None, None]).sum((1, 2, 3))
        bias = bias + enc.img_mod_embed.data.reshape(-1)  # modality embedding is a constant add
        self.patch = nn.Conv2d(3, w.shape[0], 16, 16)
        self.patch.weight.data.copy_(w_rgb.flip(1))  # BGR channel order
        self.patch.bias.data.copy_(bias)
        cos, sin = rope_tables(Hp, Wp, enc.embed_dim // enc.num_heads)
        self.blocks = nn.ModuleList(Block(b, cos, sin, enc.num_heads) for b in enc.blocks)
        self.norm = enc.norms_block[-1]
        self.N = Hp * Wp

    def forward(self, image):
        x = self.patch(image.permute(0, 3, 1, 2))            # [1, 768, Hp, Wp]
        x = x.reshape(1, x.shape[1], self.N).permute(0, 2, 1)  # [1, N, 768]
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


def parse_size(s):
    W, H = (int(v) for v in s.lower().split("x"))
    assert W % 16 == 0 and H % 16 == 0
    return W, H


def test_frame(W, H):
    cap = cv2.VideoCapture(ARGS.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_INDEX)
    ok, f = cap.read()
    assert ok, ARGS.video
    (f,), _ = wm.crop_43([f], center_x=f.shape[1] / 2)
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)  # BGR uint8


def reference(enc, bgr, W, H):
    x = wm.to_tensor(bgr, W, H)[None, :, None]  # [1, 3, 1, H, W], same path as the look test
    with torch.no_grad():
        return enc(x)[0].numpy()


def diff(a, b):
    a, b = a.reshape(-1, a.shape[-1]).astype(np.float64), b.reshape(-1, b.shape[-1]).astype(np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return {"max_abs": float(np.abs(a - b).max()), "ref_abs_max": float(np.abs(a).max()),
            "cos_mean": float(cos.mean()), "cos_min": float(cos.min())}


def build(W, H):
    enc = wm.load_vjepa21_vitb("cpu")
    return enc, VitbImage(enc, W, H).eval()


def cmd_verify(a):
    W, H = parse_size(a.size)
    enc, wrap = build(W, H)
    bgr = test_frame(W, H)
    ref = reference(enc, bgr, W, H)
    with torch.no_grad():
        out = wrap(torch.from_numpy(bgr.astype(np.float32))[None])[0].numpy()
        traced = torch.jit.trace(wrap, torch.from_numpy(bgr.astype(np.float32))[None])
        out_t = traced(torch.from_numpy(bgr.astype(np.float32))[None])[0].numpy()
    r = {"size": a.size, "shape": list(out.shape), "wrapper_vs_pytorch": diff(ref, out),
         "traced_vs_pytorch": diff(ref, out_t)}
    print(json.dumps(r, indent=1))
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, f"ref-{a.size}.npy"), ref)
    cv2.imwrite(os.path.join(OUT, f"frame-{a.size}.png"), bgr)


def cmd_compile(a):
    import qai_hub as hub
    W, H = parse_size(a.size)
    _, wrap = build(W, H)
    x = torch.from_numpy(test_frame(W, H).astype(np.float32))[None]
    traced = torch.jit.trace(wrap, x)
    dev = hub.Device(attributes="chipset:qualcomm-qcs9075")
    job = hub.submit_compile_job(model=traced, device=dev, name=f"vjepa21-vitb-img-{a.size}",
                                 input_specs={"image": ((1, H, W, 3), "float32")},
                                 options="--target_runtime tflite " + a.options)
    print("compile job", job.job_id)


def cmd_check(a):
    """Profile + inference on the farm device, download, diff."""
    import qai_hub as hub
    W, H = parse_size(a.size)
    dev = hub.Device(attributes="chipset:qualcomm-qcs9075")
    cj = hub.get_job(a.compile_job)
    model = cj.get_target_model()
    assert model is not None, cj.get_status()
    path = os.path.join(wm.ROOT, "models", f"vjepa21_vitb_img_{W}x{H}_float.tflite")
    model.download(path)
    print("downloaded", path)
    bgr = test_frame(W, H)
    pj = hub.submit_profile_job(model=model, device=dev, name=f"vjepa21-vitb-img-{a.size}")
    ij = hub.submit_inference_job(model=model, device=dev, name=f"vjepa21-vitb-img-{a.size}",
                                  inputs={"image": [bgr.astype(np.float32)[None]]})
    print("profile job", pj.job_id, "inference job", ij.job_id)
    prof = pj.download_profile()
    with open(os.path.join(OUT, f"profile-{a.size}.json"), "w") as f:
        json.dump(prof, f, indent=1)
    out = ij.download_output_data()
    y = np.asarray(list(out.values())[0][0])
    ref = np.load(os.path.join(OUT, f"ref-{a.size}.npy"))
    s = prof["execution_summary"]
    layers = prof.get("execution_detail", [])
    units = {}
    for l in layers:
        units[l.get("compute_unit")] = units.get(l.get("compute_unit"), 0) + 1
    r = {"size": a.size, "compile_job": a.compile_job, "profile_job": pj.job_id,
         "inference_job": ij.job_id, "farm_ms": s["estimated_inference_time"] / 1000,
         "peak_mem_mb": s.get("estimated_inference_peak_memory", 0) / 2**20,
         "layers_by_unit": units, "out_shape": list(y.shape), "farm_vs_pytorch": diff(ref, y)}
    print(json.dumps(r, indent=1))
    with open(os.path.join(OUT, f"summary-{a.size}.json"), "w") as f:
        json.dump(r, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["verify", "compile", "check"])
    p.add_argument("--size", default="512x384")
    p.add_argument("--options", default="")
    p.add_argument("--compile-job")
    p.add_argument("--video", default=FRAME_VIDEO, help="any video: frame 100, 4:3 center crop, is the test frame")
    a = ARGS = p.parse_args()
    {"verify": cmd_verify, "compile": cmd_compile, "check": cmd_check}[a.cmd](a)
