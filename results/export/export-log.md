# Step 2a: V-JEPA 2.1 ViT-B/16 image mode to float TFLite (2026-12-10)

Mac and AI Hub only; nothing has run on the board yet. Device: `hub.Device(attributes="chipset:qualcomm-qcs9075")`
(Dragonwing IQ-9075 EVK). Client: a Python venv (qai-hub 0.53.0, torch 2.11.0, arm64).

## Wrapper (`scripts/export_vitb.py`, class `VitbImage`)
A static re-statement of the encoder's image-mode forward:
- Input `image`: [1, H, W, 3] float32, **BGR, 0..255, NHWC** (a cv2 frame resized to WxH with
  INTER_AREA, `.astype(np.float32)[None]`). BGR->RGB, /255 and the ImageNet mean/std are folded
  into the patch-embed weights, and so is the image modality embedding.
- Conv3d (tubelet 1) patch embed -> Conv2d.
- RoPE precomputed for the fixed grid (cos/sin constants, `interpolate_rope` scaling kept); the
  pair-swap is folded into extra rows of the qkv linear (768 -> 3840), so no 5D tensors, strided
  slices, complex numbers or dynamic shapes. Attention is matmul + softmax; 1/sqrt(64) folded into q.
- Output `output_0`: [1, (H/16)*(W/16), 768] float32, the final-norm features (row-major tiles).

Test frame: a stock basketball clip (not shipped), frame 100, center 4:3 crop
(`results/export/frame-<size>.png`); reference = original `load_vjepa21_vitb()` on [1,3,1,H,W].

## Commands
```
venv/bin/python scripts/export_vitb.py verify  --size 512x384   # and 384x288
venv/bin/python scripts/export_vitb.py compile --size 512x384   # torch.jit.trace -> --target_runtime tflite
venv/bin/python scripts/export_vitb.py check   --size 512x384 --compile-job jp1967025
venv/bin/python scripts/export_vitb.py check   --size 384x288 --compile-job jgox8oyqg
```
`check` downloads the TFLite, submits a profile job and an inference job on the same frame, and
writes `profile-<size>.json` and `summary-<size>.json` here.

## Jobs and results
| Size (WxH) | Tiles | Compile | Profile | Inference | Farm ms | Layers on NPU | Farm vs PyTorch cos mean / min | max abs (ref max) |
|---|---|---|---|---|---|---|---|---|
| 512x384 | 32x24 = 768 | jp1967025 | j56xwrj65 | jpv87exkg | 46.07 | 600 / 600 | 0.99973 / 0.99625 | 0.54 (27.0) |
| 384x288 | 24x18 = 432 | jgox8oyqg | jgldlozj5 | jp3d6x33g | 24.37 | 600 / 600 | 0.99973 / 0.99696 | 0.42 (27.1) |

Farm ms are relative only (farm runs 1.4-1.9x faster than the board at the default perf mode); never
quote them as board latency. Peak memory on the farm: 204 MB for both.

Numerical checks (per-token cosine, mean / min; max abs diff):
| Check | 512x384 | 384x288 |
|---|---|---|
| Wrapper (eager) vs original PyTorch, CPU fp32 | 1.0000000 / 1.0000000; 1.3e-4 | 1.0000000 / 1.0000000; 7.9e-5 |
| Traced wrapper vs original | identical to eager | not run separately |
| Downloaded TFLite on Mac LiteRT CPU (XNNPACK) vs original | 1.0000000 / 1.0000000; 1.2e-4 | 1.0000000 / 1.0000000; 7.5e-5 |
| AI Hub inference job (farm NPU) vs original | 0.99973 / 0.99625; 0.54 | 0.99973 / 0.99696; 0.42 |

The farm-NPU gap (cos 0.9997) is consistent with fp16 execution on HTP; the graph itself is exact on CPU.

## Files
- `models/vjepa21_vitb_img_512x384_float.tflite` (404 MB) and `models/vjepa21_vitb_img_384x288_float.tflite`
  (402 MB), gitignored by `models/*.tflite`. Size is fp32 weights plus the widened qkv (+57 MB).
- `results/export/profile-<size>.json` (full AI Hub profile), `summary-<size>.json`, `ref-<size>.npy`
  (PyTorch reference output on the test frame, for the board diff), `frame-<size>.png` (the input).

## For the board run (untested there)
- Delegate: `/usr/lib/libQnnTFLiteDelegate.so`, `backend_type "htp"`, `htp_performance_mode "1"`,
  `htp_device_id "0"`, `cache_dir` (existing dir) + `model_token` with size and mtime: float graph
  preparation of a 400 MB model will take seconds on first load.
- Feed `cv2.imread('results/export/frame-512x384.png').astype(np.float32)[None]` and diff against
  `ref-512x384.npy` (per-token cosine) to prove the board matches.
