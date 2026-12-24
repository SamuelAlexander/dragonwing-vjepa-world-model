#!/usr/bin/env bash
# Download the compiled models and the reference outputs from release v1.0 into models/ and
# results/export/, and check each against SHA256SUMS. About 3.4 GB.
#
#   scripts/fetch_models.sh
#   BASE=file:///path/to/dist scripts/fetch_models.sh     # from a local copy instead
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${BASE:-https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/releases/download/v1.0}"
mkdir -p models results/export
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
curl -fsSL "$BASE/SHA256SUMS" -o /tmp/vjepa-SHA256SUMS.$$
while read -r want name; do
  name="${name#\*}"
  case "$name" in
    *.tflite) dest="models/$name" ;;
    *.npy) dest="results/export/$name" ;;
    *) continue ;;
  esac
  if [ -f "$dest" ] && [ "$(sha "$dest")" = "$want" ]; then echo "ok    $dest (already here)"; continue; fi
  echo "fetch $dest"
  curl -fL --progress-bar "$BASE/$name" -o "$dest.part"
  [ "$(sha "$dest.part")" = "$want" ] || { echo "checksum mismatch: $name" >&2; rm -f "$dest.part"; exit 1; }
  mv "$dest.part" "$dest"
  echo "ok    $dest"
done < /tmp/vjepa-SHA256SUMS.$$
rm -f /tmp/vjepa-SHA256SUMS.$$
