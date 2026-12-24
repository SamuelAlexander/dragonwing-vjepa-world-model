#!/usr/bin/env bash
# Time the live app as shipped, on the IQ-9075: panels 1 to 3, then all four panels three times
# on each lounge clip (alternating), then the webcam. Pins the CPU governor and puts it back.
# Saves only logs and scores, no video.
#
#   scripts/board_rerun.sh OUT_DIR [/dev/videoN]
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=$1; CAM=${2:-}
mkdir -p "$OUT"
GOV=/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
WAS=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
trap 'echo "$WAS" | sudo tee $GOV >/dev/null' EXIT
echo performance | sudo tee $GOV >/dev/null
live() { # name, source, extra arguments
  local name=$1 src=$2; shift 2
  timeout 120 venv/bin/python scripts/wm_live.py --source "$src" --perf burst --layout grid --pick 0.76,0.40 \
    --log "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1 || echo "$name: exit $?"
  tail -c 700 "$OUT/$name.log" | grep -o '"draw_ms_p50.*' || true
}
live panels3-file test-data/lounge-vanish.mp4 --out /tmp/rerun.mp4
for r in 1 2 3; do
  live "vanish-run$r" test-data/lounge-vanish.mp4 --surprise tflite --out /tmp/rerun.mp4
  live "original-run$r" test-data/lounge-original.mp4 --surprise tflite --out /tmp/rerun.mp4
done
if [ -n "$CAM" ]; then
  live panels3-camera "$CAM" --max-frames 200 --out /tmp/rerun.mp4
  live camera "$CAM" --surprise tflite --max-frames 250 --out /tmp/rerun.mp4
fi
rm -f /tmp/rerun.mp4
