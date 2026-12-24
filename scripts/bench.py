"""Check and time the V-JEPA 2.1 encoder on the IQ-9075: is the NPU right, and how fast is it?

Pin the governor before running and reset it after:

    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
    python3 scripts/bench.py --size 512x384
    echo schedutil   | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

For each configuration (CPU with 8 threads, NPU core 0 at the delegate's default clock,
NPU core 0 at htp_performance_mode "1"): load, run the reference frame once (graph
preparation, reported separately), diff the output against PyTorch's
(results/export/ref-WxH.npy, per-tile cosine), then 5 warm-up and 50 timed invokes.
Invoke-only: the tensor copy and the resize are outside the timer. One row per
configuration goes to results/bench_log.csv.
"""
import argparse
import csv
import os
import statistics
import time

import cv2
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter, load_delegate
except ImportError:
    from tflite_runtime.interpreter import Interpreter, load_delegate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QNN_DELEGATE = "/usr/lib/libQnnTFLiteDelegate.so"

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="512x384")
ap.add_argument("--runs", type=int, default=50)
ap.add_argument("--configs", default="cpu8,npu-default,npu-burst")
ap.add_argument("--core", default="0")
ap.add_argument("--csv", default=os.path.join(ROOT, "results", "bench_log.csv"))
args = ap.parse_args()

model = os.path.join(ROOT, "models", f"vjepa21_vitb_img_{args.size}_float.tflite")
x = cv2.imread(os.path.join(ROOT, "results", "export", f"frame-{args.size}.png")).astype(np.float32)[None]
ref = np.load(os.path.join(ROOT, "results", "export", f"ref-{args.size}.npy")).reshape(-1, 768)
gov = "unknown"
try:
    with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
        gov = f.read().strip()
except OSError:
    pass
print(f"model {os.path.basename(model)}  governor={gov}  runs={args.runs}")
if gov != "performance":
    print("WARNING: governor is not 'performance'; these are smoke-grade numbers")


def make(cfg):
    if cfg == "cpu8":
        return Interpreter(model_path=model, num_threads=8)
    opts = {"backend_type": "htp", "htp_device_id": args.core}
    if cfg == "npu-burst":
        opts["htp_performance_mode"] = "1"
    return Interpreter(model_path=model, experimental_delegates=[load_delegate(QNN_DELEGATE, options=opts)])


rows = []
for cfg in args.configs.split(","):
    t0 = time.perf_counter()
    it = make(cfg)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    it.set_tensor(inp["index"], x)
    it.invoke()
    first = (time.perf_counter() - t0) * 1000
    y = it.get_tensor(out["index"]).reshape(-1, 768)
    cos = (y * ref).sum(1) / (np.linalg.norm(y, axis=1) * np.linalg.norm(ref, axis=1) + 1e-9)
    for _ in range(5):
        it.invoke()
    ts = []
    for _ in range(args.runs):
        t1 = time.perf_counter()
        it.invoke()
        ts.append((time.perf_counter() - t1) * 1000)
    row = {"date": time.strftime("%Y-%m-%d %H:%M"), "model": os.path.basename(model), "config": cfg,
           "core": args.core if cfg != "cpu8" else "", "mean_ms": round(statistics.mean(ts), 2),
           "p50_ms": round(statistics.median(ts), 2), "p90_ms": round(float(np.percentile(ts, 90)), 2),
           "load_and_first_ms": round(first, 0), "cos_mean": round(float(cos.mean()), 5),
           "cos_min": round(float(cos.min()), 5), "max_abs": round(float(np.abs(y - ref).max()), 3),
           "runs": args.runs, "governor": gov}
    rows.append(row)
    print(f"{cfg:<12} mean {row['mean_ms']:8.2f} ms  p50 {row['p50_ms']:8.2f}  p90 {row['p90_ms']:8.2f}  "
          f"first {row['load_and_first_ms']:6.0f} ms  cos {row['cos_mean']:.5f} (min {row['cos_min']:.5f})")
    del it

new = not os.path.exists(args.csv)
with open(args.csv, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    if new:
        w.writeheader()
    w.writerows(rows)
print("appended", len(rows), "rows to", args.csv)
