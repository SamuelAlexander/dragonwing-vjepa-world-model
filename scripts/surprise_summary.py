"""Summarize the cached surprise runs (cache/<clip>_surprise.npz from wm_extract.py) as robust
z-scores, the numbers the README quotes, into results/surprise-summary.json.

z = (window error - median) / (MAD * 1.4826), the baseline being a control clip's windows
(surprise_curve.py uses the same formula).

  venv/bin/python scripts/surprise_summary.py
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = {"desk": 24, "desk_cut": 24, "basketball": 25, "lounge_original": 24, "lounge_vanish": 24}
# clip -> the control whose windows give the baseline
CONTROL = {"desk": "desk", "basketball": "basketball", "desk_cut": "desk_cut",
           "lounge_original": "lounge_original", "lounge_vanish": "lounge_original"}


def load(name):
    return np.load(os.path.join(ROOT, "cache", f"{name}_surprise.npz"))


out = {}
for name, ctrl in CONTROL.items():
    d, c = load(name), load(ctrl)
    med = float(np.median(c["vals"]))
    mad = float(np.median(np.abs(c["vals"] - med)) * 1.4826)
    z = (d["vals"] - med) / mad
    i = int(np.argmax(z))
    top2 = sorted(((round(float(v), 1), int(e)) for v, e in zip(z, d["ends"])), reverse=True)[:2]
    out[name] = {
        "control": ctrl, "windows": int(len(z)), "nf": int(d["nf"]), "stride": int(d["stride"]),
        "seconds": round((int(d["ends"][-1]) + 1) / FPS[name], 1),
        "max_z": round(float(z[i]), 1), "max_z_window_end_frame": int(d["ends"][i]),
        "max_z_seconds": round(int(d["ends"][i]) / FPS[name], 2),
        "top2_z_and_end_frame": top2,
    }
for name, r in out.items():
    print(name, r)
with open(os.path.join(ROOT, "results", "surprise-summary.json"), "w") as f:
    json.dump(out, f, indent=1)
