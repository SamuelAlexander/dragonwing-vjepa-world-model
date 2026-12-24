"""Set panel 4's meter thresholds from the board's own surprise scores on untouched footage.

Reads the per-window z-scores that wm_live.py --surprise tflite --log wrote for each control
clip (results/thresholds/<clip>.json, "surprise_trace"), pools every scored window (the first
`warm` windows of each clip have no score yet), and takes:
  "hm?"        from the 95th percentile: 1 window in 20 of ordinary footage reaches it;
  "surprised!" from the 99th percentile: 1 window in 100 does.
Writes summary.json into the folder it read. wm_live.py uses results/thresholds/summary.json for
the tflite surprise backend.

  venv/bin/python scripts/thresholds.py                      # the nine clips shipped here
  venv/bin/python scripts/thresholds.py results/my-camera    # your own logs, in their own folder
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "thresholds")

clips, pooled = {}, []
for p in sorted(glob.glob(os.path.join(DIR, "*.json"))):
    name = os.path.basename(p)[:-5]
    if name == "summary":
        continue
    d = json.load(open(p))
    z = np.array([t[2] for t in d.get("surprise_trace") or [] if t[2] is not None], float)
    if not len(z):
        continue
    pooled.extend(z)
    clips[name] = {"frames": d["frames"], "windows": int(len(z)), "max_z": round(float(z.max()), 2),
                   "p95": round(float(np.percentile(z, 95)), 2), "fps_end_to_end": d["fps_end_to_end"],
                   "surprise_ms_p50": d["surprise_ms_p50"]}
if not pooled:
    raise SystemExit(f"{DIR}: no log with scored windows (wm_live.py --surprise tflite --log)")
z = np.array(pooled)
p95, p99 = float(np.percentile(z, 95)), float(np.percentile(z, 99))
summary = {
    "rule": "hm = 95th percentile, surprised = 99th percentile of every scored window on untouched clips",
    "windows": int(len(z)), "clips": len(clips),
    "p50": round(float(np.median(z)), 2), "p95": round(p95, 2), "p99": round(p99, 2), "max": round(float(z.max()), 2),
    "z_hm": round(p95, 1), "z_wow": round(p99, 1),
    "per_clip": clips,
}
over = int((z >= summary["z_wow"]).sum())
running = sum(c["frames"] / c["fps_end_to_end"] for c in clips.values())
summary.update(windows_at_or_over_surprised=over, running_seconds=round(running),
               seconds_per_surprised_window=round(running / max(over, 1)))
print(json.dumps(summary, indent=1))
with open(os.path.join(DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
