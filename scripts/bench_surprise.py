"""Time the two surprise graphs (V-JEPA 2 ViT-L target and context+predictor) on the NPU.

Inputs are a real window of the lounge vanish clip (results/export/surprise-<variant>-window.npy);
each graph's output is compared with PyTorch on the Mac (ref-target.npy, ref-ctxpred.npy), and
so is the surprise map they give together. Times are invoke only.

  venv/bin/python scripts/bench_surprise.py --core 1 --perf burst --runs 20
"""
import argparse
import os
import time

import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="nf8c3s2")
ap.add_argument("--core", default="1")
ap.add_argument("--perf", default="burst", choices=["default", "burst"])
ap.add_argument("--runs", type=int, default=20)
args = ap.parse_args()

opts = {"backend_type": "htp", "htp_device_id": args.core}
if args.perf == "burst":
    opts["htp_performance_mode"] = "1"
gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
print(f"governor={gov} core={args.core} perf={args.perf} runs={args.runs}")
EXP = os.path.join(ROOT, "results", "export")
window = np.load(os.path.join(EXP, f"surprise-{args.variant}-window.npy"))
total, outs = 0.0, {}


def cos(a, b):
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return c.mean(), c.min()


for part in ("target", "ctxpred"):
    path = os.path.join(ROOT, "models", f"vjepa2_vitl_{part}_{args.variant}_float.tflite")
    t0 = time.perf_counter()
    it = Interpreter(model_path=path, experimental_delegates=[
        load_delegate("/usr/lib/libQnnTFLiteDelegate.so", options=opts)])
    it.allocate_tensors()
    d = it.get_input_details()[0]
    it.set_tensor(d["index"], np.ascontiguousarray(window[: d["shape"][0]]))
    t1 = time.perf_counter()
    it.invoke()
    first = (time.perf_counter() - t1) * 1e3
    for _ in range(3):
        it.invoke()
    ts = []
    for _ in range(args.runs):
        t = time.perf_counter()
        it.invoke()
        ts.append((time.perf_counter() - t) * 1e3)
    ts = np.array(ts)
    total += ts.mean()
    shapes = [tuple(d["shape"]) for d in it.get_input_details()]
    print(f"{part:8s} inputs {shapes}  load {t1 - t0:.1f} s  first {first:.0f} ms  "
          f"mean {ts.mean():.1f} ms  p50 {np.median(ts):.1f}  p90 {np.percentile(ts, 90):.1f}", flush=True)
    out = it.get_tensor(it.get_output_details()[0]["index"]).copy()
    ref = np.load(os.path.join(EXP, f"surprise-{args.variant}-ref-{part}.npy"))
    outs[part] = (out, ref)
    cm, cmin = cos(out, ref)
    print(f"{part:8s} vs PyTorch: cos {cm:.5f} (min {cmin:.5f})  max_abs {np.abs(out - ref).max():.4f}", flush=True)
    del it
s_npu = np.abs(outs["ctxpred"][0] - outs["target"][0]).mean(-1).ravel()
s_ref = np.abs(outs["ctxpred"][1] - outs["target"][1]).mean(-1).ravel()
print(f"surprise map vs PyTorch: mean {s_npu.mean():.4f} vs {s_ref.mean():.4f}, "
      f"tile correlation {np.corrcoef(s_npu, s_ref)[0, 1]:.4f}")
print(f"one surprise window (target + ctxpred): {total:.1f} ms")
