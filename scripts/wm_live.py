"""How a world model sees, live: V-JEPA 2.1 on the NPU, from a camera or a video file.

Every frame: cut the 4:3 middle, resize it to the model's input, run V-JEPA 2.1 ViT-B
(image mode) and draw the four lenses (scripts/wm_draw.py). Encoding runs in its own thread,
ahead of the drawing. Surprise, when enabled, runs in a second thread, about twice a second,
on an 8-frame window (tflite) or a 16-frame one (torch), and the lenses show the newest
result.

  python3 scripts/wm_live.py --source test-data/lounge-vanish.mp4 --out results/live/x.mp4
  python3 scripts/wm_live.py --source /dev/video2 --display          # MX Brio, click a tile
  python3 scripts/wm_live.py --source CLIP --backend torch            # on a computer, no NPU

Options:
  --backend tflite|torch     tflite: LiteRT + the QNN delegate on the NPU (the board);
                             torch: PyTorch on MPS or CPU (the Mac, for development)
  --model PATH               the .tflite (default models/vjepa21_vitb_img_512x384_float.tflite)
  --core 0|1                 NPU core for the encoder (htp_device_id)
  --perf default|burst|...   htp_performance_mode; "burst" is "1" (report it with numbers)
  --surprise none|torch|tflite  the surprise thread (V-JEPA 2 ViT-L predictor); torch on the Mac,
                             tflite on NPU core --surprise-core (graphs from export_surprise.py)
  --layout grid|hero|dashboard, --pick X,Y (fractions of the 4:3 frame), --max-frames N
  --display                  full-screen window on the board's monitor; click a tile to pick it

Keys with --display: q quits, 1-4 show one lens big (dashboard), 0 back to the grid.
Prints one line of timings per second and a summary at the end (also as JSON with --log).
"""
import argparse
import json
import os
import queue
import signal
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_draw as wd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QNN_DELEGATE = "/usr/lib/libQnnTFLiteDelegate.so"
PERF = {"default": None, "burst": "1", "sustained_high": "2", "high": "3", "balanced": "5"}

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True, help="video file, /dev/videoN or a camera index")
ap.add_argument("--backend", default="tflite", choices=["tflite", "torch"])
ap.add_argument("--model", default=os.path.join(ROOT, "models", "vjepa21_vitb_img_512x384_float.tflite"))
ap.add_argument("--size", default="512x384", help="encoder input WxH (torch backend)")
ap.add_argument("--core", default="0")
ap.add_argument("--perf", default="burst", choices=list(PERF))
ap.add_argument("--threads", type=int, default=8, help="CPU threads if the delegate is off")
ap.add_argument("--surprise", default="none", choices=["none", "torch", "tflite"])
ap.add_argument("--surprise-variant", default="nf8c3s2", help="models/vjepa2_vitl_{target,ctxpred}_<variant>_float.tflite")
ap.add_argument("--surprise-core", default="1", help="NPU core for the surprise graphs")
ap.add_argument("--layout", default="grid", choices=["grid", "hero", "dashboard"])
ap.add_argument("--pick", default="0.5,0.45")
ap.add_argument("--out", default="")
ap.add_argument("--display", action="store_true")
ap.add_argument("--max-frames", type=int, default=0)
ap.add_argument("--start", type=int, default=0, help="skip this many frames of a file")
ap.add_argument("--log", default="", help="write the run summary as JSON here")
ap.add_argument("--label", default="", help="source note for the stats bar")
args = ap.parse_args()


# ------------------------------------------------------------------ encoders
class TFLiteEncoder:
    """The exported encoder: input [1, H, W, 3] float32 BGR 0..255 (normalization is inside
    the graph), output [1, H/16 * W/16, 768]."""

    def __init__(self, path, backend_npu=True):
        try:
            from ai_edge_litert.interpreter import Interpreter, load_delegate
        except ImportError:
            from tflite_runtime.interpreter import Interpreter, load_delegate
        delegates = []
        if backend_npu:
            opts = {"backend_type": "htp", "htp_device_id": args.core}
            if PERF[args.perf]:
                opts["htp_performance_mode"] = PERF[args.perf]
            # cache the prepared graph: a 400 MB float graph takes seconds to prepare
            cache = os.path.join(ROOT, "cache", "qnn")
            os.makedirs(cache, exist_ok=True)
            st = os.stat(path)
            opts["cache_dir"] = cache
            opts["model_token"] = f"{os.path.basename(path)}-{st.st_size}-{int(st.st_mtime)}"
            delegates = [load_delegate(QNN_DELEGATE, options=opts)]
        self.it = Interpreter(model_path=path, experimental_delegates=delegates,
                              num_threads=args.threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        _, self.h, self.w, _ = self.inp["shape"]
        self.gh, self.gw = self.h // 16, self.w // 16

    def __call__(self, crop):
        x = cv2.resize(crop, (self.w, self.h), interpolation=cv2.INTER_AREA)
        self.it.set_tensor(self.inp["index"], x[None].astype(np.float32))
        t0 = time.perf_counter()
        self.it.invoke()
        ms = (time.perf_counter() - t0) * 1000
        y = self.it.get_tensor(self.out["index"])[0]
        return y.reshape(self.gh, self.gw, -1), ms


class TorchEncoder:
    def __init__(self):
        import torch
        import wm_common as wc
        self.torch, self.wc = torch, wc
        self.dev = wc.device()
        self.enc = wc.load_vjepa21_vitb(self.dev)
        self.w, self.h = (int(v) for v in args.size.split("x"))
        self.gh, self.gw = self.h // 16, self.w // 16

    def __call__(self, crop):
        x = self.wc.to_tensor(crop, self.w, self.h)[None, :, None].to(self.dev)
        with self.torch.no_grad():
            t0 = time.perf_counter()
            y = self.enc(x)
            self.wc.sync(self.dev)
            ms = (time.perf_counter() - t0) * 1000
        return y[0].float().cpu().numpy().reshape(self.gh, self.gw, -1), ms


# ------------------------------------------------------------------ surprise thread
class SurpriseThread:
    """Keeps the last 31 frames (16 at stride 2) and scores the newest window whenever the
    previous one is done: V-JEPA 2 ViT-L sees the first 12 frames, predicts the last 4."""

    NF, STRIDE = 16, 2

    def __init__(self):
        import torch
        import torch.nn.functional as F
        import wm_common as wc
        self.torch, self.F, self.wc = torch, F, wc
        self.dev = wc.device()
        self.ctx, self.tgt, self.pred = wc.load_vjepa2_vitl(self.dev)
        S, CTX = 256, 6
        tpt = (S // 16) ** 2
        self.S = S
        self.ctx_idx = torch.arange(CTX * tpt, device=self.dev)[None]
        self.tgt_idx = torch.arange(CTX * tpt, self.NF // 2 * tpt, device=self.dev)[None]
        self.frames = deque(maxlen=(self.NF - 1) * self.STRIDE + 1)
        self.jobs, self.result, self.ms = queue.Queue(maxsize=1), None, deque(maxlen=50)
        self.norm = wd.SurpriseNorm()
        threading.Thread(target=self._run, daemon=True).start()

    def push(self, crop):
        self.frames.append(self.wc.to_tensor(crop, self.S, self.S))
        if len(self.frames) == self.frames.maxlen and self.jobs.empty():
            clip = self.torch.stack(list(self.frames)[:: self.STRIDE])  # 16, 3, S, S
            self.jobs.put(clip)

    def _run(self):
        torch, F = self.torch, self.F
        while True:
            clip = self.jobs.get().permute(1, 0, 2, 3)[None].to(self.dev)
            t0 = time.perf_counter()
            with torch.no_grad():
                z = self.ctx(clip, masks=[self.ctx_idx])
                h = self.tgt(clip)
                h = F.layer_norm(h, (h.size(-1),))[:, self.tgt_idx[0]]
                err = (self.pred(z, [self.ctx_idx], [self.tgt_idx], mask_index=0) - h).abs().mean(-1)[0]
            m = err.reshape(2, self.S // 16, self.S // 16).float().cpu().numpy().mean(0)
            self.ms.append((time.perf_counter() - t0) * 1000)
            self.result = self.norm(float(m.mean()), m)


class TFLiteSurpriseThread:
    """Panel 4 on the NPU: the two graphs from export_surprise.py (V-JEPA 2 ViT-L, 256 px).
    `target` reads the whole window, `ctxpred` its first CTX tubelets and predicts the rest;
    surprise is mean |pred - target| per tile. Window length and context come from the graphs'
    input shapes (nf8c3s2: 8 frames at stride 2, 3 context tubelets, 1 predicted)."""

    STRIDE = 2

    def __init__(self, variant, core, perf):
        S = 256
        self.S = S
        try:
            from ai_edge_litert.interpreter import Interpreter, load_delegate
        except ImportError:
            from tflite_runtime.interpreter import Interpreter, load_delegate
        opts = {"backend_type": "htp", "htp_device_id": core}
        if PERF[perf]:
            opts["htp_performance_mode"] = PERF[perf]
        cache = os.path.join(ROOT, "cache", "qnn")
        os.makedirs(cache, exist_ok=True)

        def load(part):
            path = os.path.join(ROOT, "models", f"vjepa2_vitl_{part}_{variant}_float.tflite")
            o = dict(opts, cache_dir=cache, model_token=f"{part}-{variant}-{int(os.path.getmtime(path))}")
            it = Interpreter(model_path=path, experimental_delegates=[load_delegate(QNN_DELEGATE, options=o)])
            it.allocate_tensors()
            return it

        self.tgt, self.cp = load("target"), load("ctxpred")
        self.nf = int(self.tgt.get_input_details()[0]["shape"][0])
        self.nctx = int(self.cp.get_input_details()[0]["shape"][0])
        self.frames = deque(maxlen=(self.nf - 1) * self.STRIDE + 1)
        self.jobs, self.result, self.ms = queue.Queue(maxsize=1), None, deque(maxlen=50)
        self.norm = wd.SurpriseNorm()
        self.n, self.trace = 0, []  # frames pushed; (last frame of window, raw error, z) per window
        # warm up both graphs (the first invoke prepares them) before the clock starts
        z = np.zeros((self.nf, S, S, 3), np.float32)
        self._score(z)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def push(self, crop):
        self.frames.append(cv2.resize(crop, (self.S, self.S), interpolation=cv2.INTER_AREA).astype(np.float32))
        self.n += 1
        if len(self.frames) == self.frames.maxlen and self.jobs.empty() and self.thread.is_alive():
            self.jobs.put((self.n - 1, np.stack(list(self.frames)[:: self.STRIDE])))  # nf, S, S, 3 BGR

    def _score(self, clip):
        self.tgt.set_tensor(self.tgt.get_input_details()[0]["index"], clip)
        self.cp.set_tensor(self.cp.get_input_details()[0]["index"], np.ascontiguousarray(clip[: self.nctx]))
        self.tgt.invoke()
        self.cp.invoke()
        t = self.tgt.get_tensor(self.tgt.get_output_details()[0]["index"])[0]
        p = self.cp.get_tensor(self.cp.get_output_details()[0]["index"])[0]
        g = self.S // 16
        return np.abs(p - t).mean(-1).reshape(-1, g, g).mean(0)

    def close(self):
        """Stop the thread and free both graphs, so the delegate closes its NPU sessions.
        Skipping this (os._exit, a crash) leaves the graphs' buffers mapped on the DSP."""
        self.jobs.put(None)
        self.thread.join(timeout=10)
        del self.tgt, self.cp

    def _run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            last, clip = job
            t0 = time.perf_counter()
            m = self._score(clip)
            self.ms.append((time.perf_counter() - t0) * 1000)
            self.result = self.norm(float(m.mean()), m)
            z = self.result[1]
            self.trace.append((last, round(float(m.mean()), 5), None if z is None else round(z, 2)))


# ------------------------------------------------------------------ source
def open_source(src):
    if src.startswith("/dev/video") or src.isdigit():
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap, True
    cap = cv2.VideoCapture(src)
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    return cap, False


cap, live = open_source(args.source)
if not cap.isOpened():
    sys.exit(f"cannot open {args.source}")
fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0

t_load = time.perf_counter()
enc = TFLiteEncoder(args.model) if args.backend == "tflite" else TorchEncoder()
if args.surprise == "tflite":
    # the board's meter: thresholds from its own scores on untouched clips (scripts/thresholds.py)
    _thr = os.path.join(ROOT, "results", "thresholds", "summary.json")
    if os.path.exists(_thr):
        _t = json.load(open(_thr))
        wd.Z_HM, wd.Z_WOW = _t["z_hm"], _t["z_wow"]
        wd.Z_FULL = 1.5 * wd.Z_WOW
        print(f"meter thresholds from {os.path.relpath(_thr, ROOT)}: hm? {wd.Z_HM}, surprised! {wd.Z_WOW}", flush=True)
sur = (SurpriseThread() if args.surprise == "torch" else
       TFLiteSurpriseThread(args.surprise_variant, args.surprise_core, args.perf) if args.surprise == "tflite" else None)
ok, frame = cap.read()
if not ok:
    sys.exit("no frames")
crop, _ = wd.crop_43(frame)
_, first_ms = enc(crop)  # the first NPU invoke prepares the graph: keep it out of the numbers
print(f"loaded in {time.perf_counter() - t_load:.1f} s; first invoke {first_ms:.0f} ms; "
      f"{enc.gw}x{enc.gh} tiles; backend {args.backend}"
      + (f", core {args.core}, perf {args.perf}" if args.backend == "tflite" else ""), flush=True)

ex = wd.Explainer(enc.gw, enc.gh, fps_src)
ex.set_pick(*(float(v) for v in args.pick.split(",")))
size = (1920, 1080) if args.layout == "dashboard" else (1440, 1080)
vw = None
if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # opencv-python 5.0 on the board segfaults when it opens an avc1 writer: use mp4v there
    for cc in (("avc1", "mp4v") if sys.platform == "darwin" else ("mp4v",)):
        vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*cc), fps_src, size)
        if vw.isOpened():
            break

state = {"lens": None, "click": None}
if args.display:
    cv2.namedWindow("world model", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("world model", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)

    cv2.setMouseCallback("world model", on_mouse)


def click_to_tile(x, y):
    """Window pixel -> (fx, fy) in the 4:3 frame, whichever panel was clicked."""
    W, H = size
    if args.layout == "dashboard" or state["lens"] is not None:
        return (x / 1440, y / H) if x < 1440 else None
    G, BAR = 12, (46 if args.layout == "grid" else 0)
    PW, PH = (W - 3 * G) // 2, (H - BAR - 3 * G) // 2
    for px, py in ((G, G), (2 * G + PW, G), (G, 2 * G + PH), (2 * G + PW, 2 * G + PH)):
        if px <= x < px + PW and py <= y < py + PH:
            return (x - px) / PW, (y - py) / PH
    return None


enc_ms, draw_ms, loop_ms = [], [], []
n, t_sec, n_sec = 0, time.perf_counter(), 0
frames_q = queue.Queue(maxsize=2)


stop = threading.Event()


def producer(first):
    """Read and encode in a thread, so the NPU works on frame t+1 while the CPU draws frame t.
    A file keeps every frame; a camera keeps only the newest, so the view never lags."""
    c = first
    while not stop.is_set():
        f, ms = enc(c)
        if live and frames_q.full():
            try:
                frames_q.get_nowait()
            except queue.Empty:
                pass
        while not stop.is_set():
            try:
                frames_q.put((c, f, ms), timeout=0.2)
                break
            except queue.Full:
                pass
        ok, fr = cap.read()
        if not ok:
            frames_q.put(None)
            return
        c, _ = wd.crop_43(fr)


prod = threading.Thread(target=producer, args=(crop,), daemon=True)
prod.start()
# Ctrl+C or kill (SIGTERM) end the loop like the last frame does, so the NPU teardown below runs
signal.signal(signal.SIGINT, lambda *_: stop.set())
signal.signal(signal.SIGTERM, lambda *_: stop.set())
while not stop.is_set():
    t0 = time.perf_counter()
    try:
        item = frames_q.get(timeout=0.5)
    except queue.Empty:
        continue
    if item is None:
        break
    crop, feat, ms = item
    enc_ms.append(ms)
    if sur is not None:
        sur.push(crop)
    t1 = time.perf_counter()
    ex.update(crop, feat, sur.result if (sur and sur.result) else None)
    stats = (f"V-JEPA 2.1 ViT-B  ·  {enc.gw}x{enc.gh} tiles  ·  encoder {np.median(enc_ms[-30:]):.0f} ms"
             + (f" ({'NPU core ' + args.core if args.backend == 'tflite' else 'PyTorch'})")
             + (f"  ·  {1000 / np.median(loop_ms[-30:]):.1f} FPS" if loop_ms else "")
             + (f"  ·  surprise {np.median(sur.ms):.0f} ms/window" if sur and sur.ms else "")
             + (f"  ·  {args.label}" if args.label else ""))
    lens = state["lens"]
    if args.layout == "dashboard" or lens is not None:
        rows = [("Encoder", f"V-JEPA 2.1 ViT-B, {enc.gw}x{enc.gh} tiles"),
                ("Per frame", f"{np.median(enc_ms[-30:]):.0f} ms")]
        img = ex.dashboard(lens if lens is not None else 0, rows, subtitle="Meta V-JEPA 2.1, live")
    else:
        img = ex.grid(stats if args.layout == "grid" else None)
    draw_ms.append((time.perf_counter() - t1) * 1000)
    if vw is not None:
        vw.write(img)
    if args.display:
        cv2.imshow("world model", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k in (ord("1"), ord("2"), ord("3"), ord("4")):
            state["lens"] = k - ord("1")
        if k == ord("0"):
            state["lens"] = None
        if state["click"]:
            p = click_to_tile(*state["click"])
            if p:
                ex.set_pick(*p)
            state["click"] = None
    loop_ms.append((time.perf_counter() - t0) * 1000)
    n += 1
    n_sec += 1
    if time.perf_counter() - t_sec >= 1.0:
        print(f"frame {n}: {n_sec / (time.perf_counter() - t_sec):.1f} FPS, encoder "
              f"{np.median(enc_ms[-n_sec:]):.1f} ms, draw {np.median(draw_ms[-n_sec:]):.0f} ms"
              + (f", surprise {np.median(sur.ms):.0f} ms/window" if sur and sur.ms else ""), flush=True)
        t_sec, n_sec = time.perf_counter(), 0
    if args.max_frames and n >= args.max_frames:
        break

if vw is not None:
    vw.release()
summary = {"source": args.source, "backend": args.backend, "core": args.core, "perf": args.perf,
           "model": os.path.basename(args.model) if args.backend == "tflite" else "pytorch",
           "tiles": f"{enc.gw}x{enc.gh}", "frames": n, "first_invoke_ms": round(first_ms, 1),
           "encoder_ms_mean": round(float(np.mean(enc_ms[1:])), 2) if len(enc_ms) > 1 else None,
           "encoder_ms_p50": round(float(np.median(enc_ms[1:])), 2) if len(enc_ms) > 1 else None,
           "draw_ms_p50": round(float(np.median(draw_ms)), 1),
           "loop_ms_p50": round(float(np.median(loop_ms)), 1),
           "fps_end_to_end": round(1000 / float(np.median(loop_ms)), 2),
           "surprise_ms_p50": round(float(np.median(sur.ms)), 0) if sur and sur.ms else None}
print(json.dumps(summary))
if args.log:
    with open(args.log, "w") as f:
        json.dump(dict(summary, surprise_trace=getattr(sur, "trace", None)), f, indent=1)
# Free the NPU in order: stop both threads, then drop the interpreters while this thread
# still runs. Never os._exit here: the delegate would leave its buffers mapped on the DSP.
stop.set()
prod.join(timeout=10)
if sur is not None and hasattr(sur, "close"):
    sur.close()
if hasattr(enc, "it"):
    del enc.it
import gc  # noqa: E402
gc.collect()
