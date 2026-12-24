# Surprise window variants (M5, step 1), 2026-12-10

Question: what is the smallest V-JEPA 2 ViT-L surprise window that still tells the vanish
from the original? Same model, mask token 0, per-tile L1 against layer-normed targets, mean
over tiles; windows every 4 frames; robust z against the original clip's own windows
(median and MAD x 1.4826, as `scripts/surprise_curve.py`). The person vanishes at frame 92
(first frame where the two clips differ: 11% of pixels by more than 30 levels).

Command (Mac, PyTorch on MPS, shared with another job, so timings are smoke-grade):

    venv/bin/python scripts/surprise_variants.py --check-base 2 \
        --variants nf8c3s2,nf8c3s2t,nf8c3s4

(An nf6c2s2 run was stopped before it finished, when the Mac ran out of memory; not tested.)

Log: `results/export/surprise-variants.log`. Caches: `cache/lounge_*_surprise-<variant>.npz`.
The script first recomputed two windows of the cached baseline and matched them exactly
(0.62079 and 0.57097).

Variant names: `nfNcCsS` = N frames at stride S, the first 2C are context (C tubelets), the
rest predicted; `t` = the target-encoder weights for the context pass too (one weight set).

| Variant | Encoder tokens (context / target) | Original peak | Vanish peak at the event | Mac ms/window |
|---|---|---|---|---|
| nf16c6s2 (current) | 1536 / 2048 | +8.9 (frame 70, a person enters) | +15.4 (window end 98) | 4993 |
| nf8c3s2 | 768 / 1024 | +4.5 (frame 98) | +11.7 (window end 94) | 961 |
| nf8c3s2t (one weight set) | 768 / 1024 | +4.0 (frame 98) | +10.5 (window end 94) | 824 |
| nf8c3s4 (same time span as current) | 768 / 1024 | +3.3 (frame 72) | +7.4 (window end 96) | 1247 |

**Chosen: nf8c3s2.** 8 frames at stride 2 (14 source frames, 0.58 s at 24 fps): 3 context
tubelets, 1 predicted. The vanish beats the original's peak by 2.6x (+11.7 against +4.5),
a wider margin than the current window (1.7x), at about a fifth of the Mac compute. The
one-weight-set variant also separates (+10.5 against +4.0), but on TFLite the two passes
are separate graphs anyway, so it saves nothing; the longer stride is weaker (+7.4).
The meter's thresholds (+4 / +8) were set on the 16-frame window and need re-checking on
the controls (desk uncut, basketball) for nf8c3s2 before the live app uses them.

# Export of nf8c3s2 (M5, step 2)

Two graphs (`scripts/export_surprise.py`); the host takes surprise = mean |pred - target| over
the 1024 channels, per tile (1 x 16 x 16):

| Graph | Input | Output | Weights |
|---|---|---|---|
| ctxpred | `frames` [6, 256, 256, 3] float32, BGR 0..255, oldest first | [1, 256, 1024] float32, predicted features of tubelet 4 | `encoder` + `predictor` |
| target | `frames` [8, 256, 256, 3] float32, same layout (the whole window) | [1, 256, 1024] float32, layer-normed target features of tubelet 4 | `target_encoder` |

Frames are the lounge crop (240, 0, 1440, 1080) resized to 256x256 with `cv2.INTER_AREA`,
frames 84..98 at stride 2 of `test-data/lounge-vanish.mp4` (the window right after the vanish).

Verify (CPU, wrapper and its trace against the original PyTorch path):

    venv/bin/python scripts/export_surprise.py verify --nf 8 --ctx 3 --stride 2 --end 98

| Graph | cos mean | cos min | max abs (ref abs max) |
|---|---|---|---|
| ctxpred | 1.0000000 | 0.9999999974 | 0.00024 (9.23) |
| target | 1.0000000 | 0.9999998 | 0.0032 (14.09) |

Surprise mean on this window: PyTorch 0.559681, wrapper 0.559681 (max tile diff 1.3e-5).
JSON: `results/export/surprise-nf8c3s2-verify.json`.

Compile (AI Hub, float TFLite, chipset qualcomm-qcs9075), 2026-12-10:

    venv/bin/python scripts/export_surprise.py compile --graph ctxpred   # jp4732eqp
    venv/bin/python scripts/export_surprise.py compile --graph target    # j5m78l9y5

Check (farm IQ-9075, float TFLite, QNN delegate at AI Hub's default settings; farm times are
for comparing graphs, not board latency):

    venv/bin/python scripts/export_surprise.py check --graph ctxpred --compile-job jp4732eqp
    venv/bin/python scripts/export_surprise.py check --graph target --compile-job j5m78l9y5 \
        --profile-job jgz6nqvo5   # the first inference job, j5wk40m35, failed with "An internal error occurred"

| Graph | File (models/, gitignored) | Farm ms | Layers | Peak mem | First load | Profile / inference job | cos mean / min vs PyTorch |
|---|---|---|---|---|---|---|---|
| ctxpred | `vjepa2_vitl_ctxpred_nf8c3s2_float.tflite`, 1459 MB | 190.4 | 1798, all NPU | 750 MB | 47.5 s | jp21eqqx5 / jpylmkkr5 | 0.99946 / 0.9977 |
| target | `vjepa2_vitl_target_nf8c3s2_float.tflite`, 1360 MB | 210.3 | 1205, all NPU | 705 MB | 62.9 s | jgz6nqvo5 / jgn4nllvp | 0.9923 / 0.793 |

The surprise itself, farm against PyTorch on the same window: mean 0.55895 against 0.55968,
a shift of -0.12 sigma in the lounge baseline's units (median 0.55674, MAD 0.00601), against
an event peak of +11.7. Per tile: correlation 0.990, worst tile off by 0.065. The target
graph's weak tokens (44 of 256 under cos 0.99) sit on the frame border (column 0, bottom
row): expect faint false spots along the edges of the map, not a wrong meter.
Summaries: `results/export/surprise-nf8c3s2-{ctxpred,target}-summary.json`, profiles beside them.
