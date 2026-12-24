#!/usr/bin/env bash
# Stage release v1.0 in dist/: the three compiled models, the PyTorch reference outputs the
# board checks compare against, the guide's videos, LICENSES.md, Meta's MIT license text and
# SHA256SUMS. scripts/fetch_models.sh downloads these files back into place.
#
#   scripts/stage_release.sh
#   gh release create v1.0 ... dist/*
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf dist && mkdir dist
for f in models/vjepa21_vitb_img_512x384_float.tflite \
         models/vjepa2_vitl_target_nf8c3s2_float.tflite \
         models/vjepa2_vitl_ctxpred_nf8c3s2_float.tflite \
         results/export/ref-512x384.npy \
         results/export/surprise-nf8c3s2-window.npy \
         results/export/surprise-nf8c3s2-ref-target.npy \
         results/export/surprise-nf8c3s2-ref-ctxpred.npy; do
  ln "$f" dist/ 2>/dev/null || cp "$f" dist/
done
for f in media/vjepa-world-model.mp4 media/vjepa-world-model-short.mp4; do
  [ -f "$f" ] && cp "$f" dist/
done
cp third_party/vjepa2/LICENSE dist/LICENSE-vjepa2.txt
cat > dist/LICENSES.md <<'TXT'
# Licenses of the files in this release

| File | What | License |
|---|---|---|
| `vjepa21_vitb_img_512x384_float.tflite` | Meta's V-JEPA 2.1 ViT-B (`vjepa2_1_vitb_dist_vitG_384.pt`), compiled for the IQ-9075 NPU with Qualcomm AI Hub | MIT, Meta Platforms (`LICENSE-vjepa2.txt`) |
| `vjepa2_vitl_target_nf8c3s2_float.tflite`, `vjepa2_vitl_ctxpred_nf8c3s2_float.tflite` | Meta's V-JEPA 2 ViT-L encoder and predictor (`vitl.pt`), split into two graphs and compiled the same way | MIT, Meta Platforms (`LICENSE-vjepa2.txt`) |
| `ref-512x384.npy`, `surprise-nf8c3s2-*.npy` | PyTorch outputs and one input window, for the board checks; the window is cut from Pexels video 14936152 | Outputs: Apache-2.0, like this repository's code. The window: Pexels license |
| `vjepa-world-model.mp4`, `vjepa-world-model-short.mp4` | The guide's videos, made from the board's output on Pexels video 14936152 and the author's webcam | Apache-2.0; the Pexels footage keeps the Pexels license |

Source of the models: https://github.com/facebookresearch/vjepa2. Check each license yourself
before you build a product on these files.
TXT
(cd dist && if command -v sha256sum >/dev/null; then sha256sum -- *; else shasum -a 256 -- *; fi) > /tmp/SHA256SUMS.$$ && mv /tmp/SHA256SUMS.$$ dist/SHA256SUMS
ls -la dist
