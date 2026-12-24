"""The README's data charts, each drawn from the logs in results/. Every number is read from them.

  venv/bin/python scripts/readme_charts.py              # all of them
  venv/bin/python scripts/readme_charts.py bench intphys

  thresholds  images/chart-thresholds.png  every scored window of the nine untouched clips
  six-runs    images/chart-six-runs.png    the vanish moment in six board runs, edit against original
  intphys     images/chart-intphys.png     ten IntPhys scenes, impossible minus possible, two scorings
  two-graphs  images/two-graphs.jpg        what ctxpred and target read, and the error between them
  bench       images/chart-bench.png       encoder time per frame, CPU against NPU
  live        images/chart-live.png        one second of the live app: three processors working at once

Needs the studio brand (STUDIO, default ~/Projects/studio) with matplotlib and fonttools.
"""
import csv
import glob
import json
import math
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
import charts as C  # noqa: E402
import layouts as L  # noqa: E402
import tokens as T  # noqa: E402

SEED = 11                 # the project's ground seed (media/brand.json)
EVENT = 92                # the first frame of lounge-vanish.mp4 without the man (make_vanish.py: 292 - 200)
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
ORDINAL = {4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh"}
CLIPS = {                 # what each clip in results/thresholds shows
    "basketball": "Basketball game", "desk": "Desk", "pexels_14936152": "Airport lounge",
    "pexels_13067503": "Train station", "pexels_14936153": "Airport seating",
    "pexels_17330545": "Station street", "pexels_27778672": "Security line",
    "pexels_36034603": "White plaza", "pexels_4473912": "Shop counter",
}
hexc, px = C.hexc, C.px


def load(*path):
    with open(os.path.join(RES, *path)) as f:
        return json.load(f)


def meter():
    """The board meter's two thresholds ("hm?", "surprised!"), as wm_live.py reads them."""
    s = load("thresholds", "summary.json")
    return s["z_hm"], s["z_wow"], s


def meter_bands(ax, hm, wow, hi):
    C.bands(ax, [(hm, wow, "warn", "hm?"), (wow, hi, "alert", "surprised!")])


def swarm(z, step, gap, limit):
    """Vertical offsets that stack the dots of each bin of width step evenly about the row."""
    off, bins = np.zeros(len(z)), {}
    for i in range(len(z)):                       # in clip order, so a stack has no slant
        bins.setdefault(int(np.floor(z[i] / step)), []).append(i)
    for idx in bins.values():
        g = min(gap, 2 * limit / max(1, len(idx) - 1))
        off[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * g
    return off


def thresholds(out):
    hm, wow, summary = meter()
    rows = {}
    for p in sorted(glob.glob(os.path.join(RES, "thresholds", "*.json"))):
        name = os.path.basename(p)[:-5]
        if name != "summary":
            rows[name] = np.array([t[2] for t in load("thresholds", name + ".json")["surprise_trace"] if t[2] is not None])
    order = sorted(rows, key=lambda n: rows[n].max())          # bottom to top
    total = sum(map(len, rows.values()))
    over = {n: int((z >= wow).sum()) for n, z in rows.items()}
    walk = "pexels_14936152"
    assert total == summary["windows"] and sum(over.values()) == summary["windows_at_or_over_surprised"]
    print(f"thresholds: {total} windows, {len(rows)} clips, hm? {hm}, surprised! {wow}, over: {over}")

    def plot(fig, ax):
        hi = max(z.max() for z in rows.values()) + 0.9
        ax.set_xlim(min(z.min() for z in rows.values()) - 0.4, hi)
        ax.set_ylim(-0.6, len(order) + 0.75)                   # headroom: the bands' words
        meter_bands(ax, hm, wow, hi)
        ax.grid(False)
        for i, n in enumerate(order):
            z = rows[n]
            y = i + swarm(z, 0.17, 0.13, 0.36)
            hot = (z >= wow) & (n == walk)
            ax.scatter(z[~hot], y[~hot], s=px(8) ** 2, color=hexc(T.TEXT), alpha=0.8, lw=0, zorder=3)
            ax.scatter(z[hot], y[hot], s=px(15) ** 2, color=hexc(T.ACCENT), lw=0, zorder=4)
        ax.text(hi - 0.15, len(order) - 0.07, f"{over[walk]} as a man walks by", fontsize=px(30),
                fontweight="bold", color=hexc(T.ACCENT), ha="right", va="center", zorder=5)
        ax.set_yticks(range(len(order)), [CLIPS[n] for n in order])
        ax.tick_params(axis="y", labelsize=px(29), labelcolor=hexc(T.TEXT))
        ax.set_xticks([0, hm, wow, 10], ["0", f"+{hm}", f"+{wow}", "+10"])
        ax.tick_params(axis="x", labelsize=px(29))

    C.chart(out, "Ordinary footage is mostly calm",
            f'Each dot is one scored window, {total:,} from {WORDS[len(rows)]} untouched clips. Of the {sum(over.values())} that '
            f'reach "surprised!", {WORDS[over[walk]]} are a man walking by close to the camera.',
            ["IQ-9075 board runs", "thresholds: these windows' 95th and 99th percentiles"], plot,
            left=270, bottom=52, right=4, top=8, top_pad=24, seed=SEED)


def at_vanish(*path):
    """The first scored window that ends on the first edited frame or later: (end frame, score)."""
    return next((t[0], t[2]) for t in load(*path)["surprise_trace"] if t[0] >= EVENT and t[2] is not None)


def six_runs(out):
    hm, wow, _ = meter()
    sets = [("Dec 10", "", "board-live4-lounge-{}-run{}.json"),
            ("Dec 24", "board-rerun-2026-12-24", "{}-run{}.json")]
    runs = [(f"{day}, run {r}", at_vanish(folder, pat.format("vanish", r)), at_vanish(folder, pat.format("original", r)))
            for day, folder, pat in sets for r in (1, 2, 3)]
    edit, orig = [r[1][1] for r in runs], [r[2][1] for r in runs]
    crossed = sum(v >= wow for v in orig)
    assert min(edit) > max(orig), "the title says every edit scored higher"
    for r in runs:
        print("six-runs:", r)
    print(f"six-runs: edit {min(edit)} to {max(edit)}, original {min(orig)} to {max(orig)}, {crossed} originals over {wow}")

    def plot(fig, ax):
        hi = max(edit) + 1.8
        ax.set_xlim(0, hi)
        ax.set_ylim(len(runs) - 0.45, -2.3)                   # headroom: the bands' words, then the two clips' names
        meter_bands(ax, hm, wow, hi)
        ax.grid(False)
        for i, (_, (_, e), (_, o)) in enumerate(runs):
            ax.plot([o, e], [i, i], color=hexc(T.HAZE), lw=px(2), zorder=2)
            for v, c, ha, dx in ((o, T.TEXT, "right", -0.32), (e, T.ACCENT, "left", 0.32)):
                ax.scatter([v], [i], s=px(22) ** 2, color=hexc(c), lw=0, zorder=4)
                ax.text(v + dx, i, f"+{Decimal(str(v)).quantize(Decimal('0.1'), ROUND_HALF_UP)}", fontsize=px(32), fontweight="bold", color=hexc(c), ha=ha, va="center", zorder=5)
        ax.text(np.mean(orig), -0.84, "unedited", fontsize=px(32), fontweight="bold", color=hexc(T.TEXT), ha="center", va="center", zorder=5)
        ax.text(np.mean(edit), -0.84, "man erased", fontsize=px(32), fontweight="bold", color=hexc(T.ACCENT), ha="center", va="center", zorder=5)
        ax.set_yticks(range(len(runs)), [r[0] for r in runs])
        ax.tick_params(axis="y", labelsize=px(30), labelcolor=hexc(T.TEXT))
        ax.set_xticks([0, hm, wow, 10, 15], ["0", f"+{hm}", f"+{wow}", "+10", "+15"])
        ax.tick_params(axis="x", labelsize=px(29))

    C.chart(out, f"The edit scored higher in all {WORDS[len(runs)]} board runs",
            f'The first score to take in the vanish, and the unedited clip\'s at the same moment. The unedited clip is also '
            f'over "surprised!" (+{wow}) in {WORDS[crossed]} of the {WORDS[len(runs)]}.',
            ["standard deviations above normal", "Dec 10, run 1 used an earlier version of the edit"], plot,
            left=245, bottom=52, right=4, top=8, top_pad=24, seed=SEED)


def scene_gaps(name):
    """Per scene: mean score of the impossible renders minus the possible ones, a render's score
    being the mean over its windows (the "mean" rows of intphys_eval.py's summary)."""
    out = []
    for rec in load("intphys", name + ".json"):
        s = {p: [np.mean(m["vals"]) for m in rec["movies"] if m["possible"] is p] for p in (True, False)}
        assert len(s[True]) == len(s[False]) == 2
        out.append((rec["quad"], float(np.mean(s[False]) - np.mean(s[True]))))
    wins = sum(g > 0 for _, g in out)
    assert f"{wins}/{len(out)}" == load("intphys", "summary.json")[name]["mean"]["quadruplets"]
    print(f"intphys {name}: {wins} of {len(out)} above zero;", ", ".join(f"{q} {g:+.5f}" for q, g in out))
    return out, wins


def intphys(out):
    data = [("Our settings", *scene_gaps("O1")), ("The paper's scoring", *scene_gaps("O1_paper"))]
    n = len(data[0][1])
    best = data[1][2]
    chance = sum(math.comb(n, k) for k in range(best, n + 1)) / 2 ** n
    print(f"intphys: {best} or more of {n} by coin: {chance:.3f}")
    vals = [g for _, gaps, _ in data for _, g in gaps]

    def plot(fig, axes):
        fig.subplots_adjust(wspace=0.07)
        for ax, (lab, gaps, wins) in zip(axes[0], data):
            ax.set_xlim(-0.7, n - 0.3)
            ax.set_ylim(min(vals) - 0.0011, max(vals) + 0.0008)
            ax.axhline(0, color=hexc(T.HAZE), lw=px(3), zorder=2)
            for i, (_, g) in enumerate(gaps):
                c = hexc(T.ACCENT if g > 0 else T.TEXT)
                ax.plot([i, i], [0, g], color=c, lw=px(5), solid_capstyle="butt", zorder=3)
                ax.scatter([i], [g], s=px(24) ** 2, marker="^" if g > 0 else "v", color=c, lw=0, zorder=4)
            ax.set_title(f"{lab}: {wins} of {n}", fontsize=px(36), fontweight="bold", color=hexc(T.TEXT), loc="left", pad=px(16))
            ax.set_xticks(range(n), [str(int(q)) for q, _ in gaps])
            ax.set_yticks([-0.002, 0, 0.002, 0.004, 0.006], ["-0.002", "0", "+0.002", "+0.004", "+0.006"])
            ax.tick_params(labelsize=px(28))
            ax.spines["bottom"].set_visible(False)
            ax.set_xlabel("scene", fontsize=px(28), color=hexc(T.TEXT_2), labelpad=px(4), fontweight="semibold")

    C.chart(out, f"{WORDS[n].capitalize()} scenes are too few to tell it from a coin",
            "Error on the two impossible renders minus the two possible ones. Above zero (copper), the impossible pair "
            "surprised the model more.",
            ["IntPhys object permanence, CC BY 4.0", f"a coin gives {best} or more of {n} about 1 time in {round(1 / chance)}"], plot,
            left=130, bottom=92, right=4, top=58, top_pad=26, seed=SEED, grid=dict(nrows=1, ncols=2, sharey="row"))


def heat(e, lo, hi):
    """Error to RGB, on panel 4's own color scale."""
    import cv2
    v = np.clip((np.asarray(e, np.float32) - lo) / (hi - lo), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_HOT), cv2.COLOR_BGR2RGB)


def two_graphs(out, variant="nf8c3s2"):
    from PIL import Image, ImageDraw
    nf, ctx, stride = map(int, re.fullmatch(r"nf(\d+)c(\d+)s(\d+)", variant).groups())
    arr = {k: np.load(os.path.join(RES, "export", f"surprise-{variant}-{k}.npy")) for k in ("window", "ref-target", "ref-ctxpred")}
    # as bench_surprise.py and export_surprise.py compare them: mean |pred - target| over the numbers of each tile
    err = np.abs(arr["ref-ctxpred"] - arr["ref-target"]).mean(-1)
    err = err.reshape(-1, 16, 16)[-1]
    end = load("export", f"surprise-{variant}-verify.json")["window_end"]
    gone = next(i for i in range(nf) if end - (nf - 1 - i) * stride >= EVENT)
    read = 2 * ctx                                              # frames ctxpred reads
    dims = arr["ref-target"].shape[-1]
    lo, hi = float(err.min()), float(err.max())
    print(f"two-graphs: frames {end - (nf - 1) * stride} to {end}, man gone from frame {gone + 1} of {nf}; "
          f"error mean {err.mean():.4f}, min {lo:.4f}, max {hi:.4f}")

    W, H = 1600, 1200
    p, m = L.pal(), 84
    img = L.ground((W, H), "low", seed=SEED)
    d = ImageDraw.Draw(img)
    L._chart_head(d, W, H, m, None, ["Panel 4 compares a prediction with what came"],
                  f"One real window: {nf} frames of the edited lounge clip. The man is gone from the {ORDINAL[gone + 1]} on.", p)
    hair_y, fy = L._chart_foot(d, W, H, m, ["PyTorch outputs", "V-JEPA 2 ViT-L", "Pexels airport lounge clip"], p)
    side, gap, split = 160, 12, 72
    X = [m + i * (side + gap) + (split - gap if i >= read else 0) for i in range(nf)]
    frames = [Image.fromarray(f.clip(0, 255).astype(np.uint8)[..., ::-1]).resize((side, side), Image.LANCZOS) for f in arr["window"]]

    def label(y, name, rest):
        w = L.put(d, (m, y), name, "Bold", 34, fill=p["text"])
        L.put(d, (m + w + 14, y), rest, "SemiBold", 34, fill=p["text2"])

    def film(y, n):
        for i in range(n):
            img.paste(frames[i], (X[i], y))
            d.rectangle((X[i], y, X[i] + 33, y + 35), fill=T.INK)
            L.put(d, (X[i] + 17, y + 27), str(i + 1), "Bold", 26, fill=T.TEXT, anchor="ms")

    span = f"{read + 1} and {nf}"
    ya, yb = 288, 520
    label(ya - 20, "ctxpred", f"reads frames 1 to {read} and predicts the tiles of {span}")
    film(ya, read)
    bx0, bx1 = X[read] - 8, X[-1] + side + 8                    # the two predicted frames, in both rows
    d.rectangle((bx0, ya - 2, bx1, ya + side + 1), fill=T.PETROL_LIT, outline=T.INFO, width=3)
    L.put(d, ((bx0 + bx1) / 2, ya + side / 2 - 8), "predicted", "Bold", 34, fill=p["text"], anchor="ms")
    L.put(d, ((bx0 + bx1) / 2, ya + side / 2 + 34), f"tiles of {span}", "SemiBold", 28, fill=p["text2"], anchor="ms")
    label(yb - 20, "target", f"reads all {WORDS[nf]} and encodes {span} as they came")
    film(yb, nf)
    d.rectangle((bx0, yb - 8, bx1, yb + side + 7), outline=T.INFO, width=3)

    ms = 336                                                    # the map: 16 x 16 tiles of 21 px
    mx, my = bx1 - ms, hair_y - 20 - ms
    cx = round((bx0 + bx1) / 2)
    d.rectangle((cx - 2, ya + side + 2, cx + 1, yb - 9), fill=T.INFO)     # predicted minus actual
    my0 = (ya + side + yb - 6) // 2
    d.ellipse((cx - 17, my0 - 17, cx + 16, my0 + 16), fill=T.INK, outline=T.INFO, width=3)
    d.rectangle((cx - 8, my0 - 2, cx + 7, my0 + 1), fill=T.TEXT)
    d.rectangle((cx - 2, yb + side + 8, cx + 1, my - 16), fill=T.INFO)
    d.polygon([(cx - 12, my - 18), (cx + 12, my - 18), (cx, my - 3)], fill=T.INFO)
    grey = np.asarray(Image.fromarray(arr["window"][-1].clip(0, 255).astype(np.uint8)[..., ::-1]).convert("L")
                      .resize((ms, ms), Image.LANCZOS), np.float32)[..., None] / 255
    big = np.repeat(np.repeat(heat(err, lo, hi), ms // 16, 0), ms // 16, 1).astype(np.float32)
    img.paste(Image.fromarray((big * (0.6 + 0.4 * grey)).astype(np.uint8)), (round(mx), round(my)))

    y = my + 40
    L.put(d, (m, y), "Their difference is the surprise map", "Bold", 40, fill=p["accent"])
    for ln in (f"Each tile's error is the mean absolute difference", f"over its {dims:,} numbers, drawn on frame {nf}. This is",
               "the raw error: the app subtracts each tile's usual", "error before it draws panel 4."):
        y += 46
        L.put(d, (m, y + 14), ln, "SemiBold", 34, fill=p["text2"])
    y += 62
    ramp = Image.fromarray(np.repeat(heat(np.linspace(lo, hi, 420)[None], lo, hi), 22, 0))
    ramp = Image.fromarray((np.asarray(ramp, np.float32) * (0.6 + 0.4 * grey.mean())).astype(np.uint8))
    w = L.put(d, (m, y + 20), f"{lo:.2f}", "Bold", 30, fill=p["text"])
    img.paste(ramp, (round(m + w + 16), round(y - 2)))
    L.put(d, (m + w + 16 + 420 + 16, y + 20), f"{hi:.2f} error", "Bold", 30, fill=p["text"])
    L._sheet_mark(img, W, m, fy, False)
    img.save(out, quality=92, subsampling=0, optimize=True)


def bench(out):
    names = {"cpu8": "CPU, 8 threads", "npu-default": "NPU, default clock", "npu-burst": "NPU, performance mode"}
    with open(os.path.join(RES, "bench_log.csv")) as f:
        logged = [r for r in csv.DictReader(f) if "512x384" in r["model"]]
    ms = {}
    for r in logged:
        assert r["config"] not in ms, f"{r['config']} is logged twice: choose a run"
        ms[r["config"]] = float(r["mean_ms"])
    cpu, best = ms["cpu8"], ms["npu-burst"]
    runs = {r["runs"] for r in logged}
    assert len(runs) == 1
    print("bench:", ms, f"{cpu / best:.2f} times")
    fmt = lambda v: f"{v:.0f} ms" if v >= 100 else f"{v:.1f} ms"      # noqa: E731

    def plot(fig, ax):
        keys = list(names)
        ax.set_xlim(0, cpu * 1.23)
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(True)
        for i, k in enumerate(keys):
            lead = k == "npu-burst"
            ax.barh(i, ms[k], height=0.27, color=hexc(T.ACCENT if lead else T.HAZE), lw=0)
            ax.text(ms[k] + cpu * 0.014, i, fmt(ms[k]), fontsize=px(42), fontweight="bold", color=hexc(T.ACCENT if lead else T.TEXT),
                    ha="left", va="center")
        ax.set_xticks([])
        ax.set_yticks(range(len(keys)), [names[k] for k in keys])
        ax.tick_params(axis="y", labelsize=px(34), labelcolor=hexc(T.TEXT))

    C.chart(out, None, "V-JEPA 2.1 ViT-B encoder at 512x384 on the IQ-9075. Performance mode is the "
            'delegate option htp_performance_mode "1".', [f"mean of {runs.pop()} timed runs", "CPU governor on performance", "scripts/bench.py"], plot,
            left=480, bottom=16, right=0, top=8, top_pad=30, seed=SEED,
            key=fmt(best), says=["per frame on the NPU,", f"{cpu / best:.0f} times faster than the CPU"])


def live(out):
    """Typical durations laid out the way wm_live.py runs, not a trace. Its producer thread encodes
    a frame, queues it and reads the next; the main loop takes it from the queue and draws it while the
    producer encodes the one after. Both turn over once per loop_ms_p50, so a frame's drawing
    starts as its encoding ends and the rest of each period is reading, copying and writing video.
    The surprise thread always has a window waiting, so its windows run back to back."""
    d = load("board-rerun-2026-12-24", "camera.json")
    enc, draw, loop, sur = (d[k] for k in ("encoder_ms_mean", "draw_ms_p50", "loop_ms_p50", "surprise_ms_p50"))
    ends = [t[0] for t in d["surprise_trace"] if t[2] is not None]
    step = (ends[-1] - ends[0]) / (len(ends) - 1) * loop
    assert max(enc, draw) < loop < enc + draw, "the title says encoding and drawing overlap"
    assert abs(step - sur) < 0.1 * sur, "the surprise windows are drawn back to back"
    print(f"live: {d['frames']} frames, encoder {enc}, draw {draw}, sum {enc + draw:.1f}, loop {loop}, "
          f"{d['fps_end_to_end']} FPS; surprise {sur} ms, a new window every {step:.0f} ms")
    span, tall, lead = 1000, 0.52, 4

    def plot(fig, ax):
        from matplotlib.patches import Rectangle
        ax.set_xlim(0, span)
        ax.set_ylim(2.42, -0.62)
        ax.grid(False)

        def box(lane, t0, ms, text, mine=False):
            a, b = max(t0, 0), min(t0 + ms, span)
            if b <= a:
                return
            ax.add_patch(Rectangle((t0, lane - tall / 2), ms, tall, fc=hexc(T.INK if mine else T.LINE),
                                   ec=hexc(T.ACCENT if mine else T.HAZE), lw=px(5 if mine else 2), zorder=4 if mine else 3))
            if b - a > 0.75 * ms:
                ax.text((a + b) / 2, lane, text, fontsize=px(32), fontweight="bold", color=hexc(T.ACCENT if mine else T.TEXT),
                        ha="center", va="center", zorder=5)

        for n in range(1, int(span / loop) + 3):               # frame 2 starts encoding at 0, while frame 1 is drawn
            t = (n - 2) * loop
            box(0, t, enc, str(n), n == lead)
            box(1, t + enc, draw, str(n), n == lead)
        t = (lead - 2) * loop
        ax.plot([t + enc] * 2, [tall / 2, 1 - tall / 2], color=hexc(T.ACCENT), lw=px(5), zorder=4)
        for x, y, ms, va in ((t + enc / 2, -tall / 2 - 0.06, enc, "bottom"), (t + enc + draw / 2, 1 + tall / 2 + 0.06, draw, "top")):
            ax.text(x, y, f"{ms:.0f} ms", fontsize=px(32), fontweight="bold", color=hexc(T.ACCENT), ha="center", va=va, zorder=5)
        for i in range(int(span / sur) + 1):
            box(2, i * sur, sur, f"one window, {sur:.0f} ms")
        for lane, (who, what) in enumerate((("NPU core 0", "encodes"), ("CPU", "draws"), ("NPU core 1", "surprise"))):
            ax.annotate(who, (0, lane), xytext=(px(-24), px(3)), textcoords="offset points", fontsize=px(32), fontweight="bold",
                        color=hexc(T.TEXT), ha="right", va="bottom", annotation_clip=False)
            ax.annotate(what, (0, lane), xytext=(px(-24), px(-3)), textcoords="offset points", fontsize=px(30),
                        color=hexc(T.TEXT_2), ha="right", va="top", annotation_clip=False)
        ax.set_yticks([])
        ax.set_xticks([0, span / 2, span], ["0", "0.5 s", "1 s"])
        ax.tick_params(axis="x", labelsize=px(29))

    C.chart(out, None, "While one NPU core encodes a frame, the CPU draws an earlier one. The other core "
            "scores surprise windows. Numbers are frames.",
            ["typical durations, queue waits left out", f"IQ-9075, {d['frames']} frames from an MX Brio"], plot,
            left=225, bottom=52, right=24, top=4, top_pad=22, seed=SEED, key=f"{d['fps_end_to_end']:.1f} FPS",
            says=[f"a new frame every {loop:.0f} ms, though each", f"takes {enc + draw:.0f} ms to encode and draw"])


CHARTS = {"thresholds": (thresholds, "chart-thresholds.png"), "six-runs": (six_runs, "chart-six-runs.png"),
          "intphys": (intphys, "chart-intphys.png"), "two-graphs": (two_graphs, "two-graphs.jpg"),
          "bench": (bench, "chart-bench.png"), "live": (live, "chart-live.png")}

if __name__ == "__main__":
    unknown = set(sys.argv[1:]) - set(CHARTS)
    if unknown:
        sys.exit(f"unknown: {', '.join(sorted(unknown))}. One or more of: {', '.join(CHARTS)}")
    for key in sys.argv[1:] or CHARTS:
        fn, name = CHARTS[key]
        fn(os.path.join(ROOT, "images", name))
        print("wrote", os.path.join("images", name))
