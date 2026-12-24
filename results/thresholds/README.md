# Panel 4 meter thresholds on the IQ-9075 (2026-12-10)

The meter's words ("hm?", "surprised!") come from the board's own surprise scores on
untouched footage, not from the computer's 16-frame window.

## Footage (nothing edited)
Nine clips, first 30 seconds of each (`ffmpeg -t 30 -c copy`), no scene cuts
(`ffmpeg select='gt(scene,0.35)'` found none):
- `desk`: the author's desk, 30 s of webcam footage
- `basketball`: the 12 s basketball stock clip
- seven Pexels clips of people in public places (17330545 and 36034603 are outdoors): 13067503, 14936152 (the full lounge clip the
  vanish edit is cut from), 14936153, 17330545, 27778672, 36034603, 4473912

## Command (board, governor pinned to performance, then back to schedutil)
```
venv/bin/python scripts/wm_live.py --source test-data/controls/<clip>.mp4 --perf burst \
  --surprise tflite --layout grid --log results/thresholds/<clip>.json --label <clip>
```
Then `venv/bin/python scripts/thresholds.py`, which pools every scored window's z (the
`surprise_trace` in each log) into `summary.json`. For your own logs, keep them in another folder
and name it: `scripts/thresholds.py results/my-camera` pools only what is there.

## Rule and result
- "hm?" = 95th percentile, "surprised!" = 99th percentile of 1066 windows: **+2.3** and **+5.3**.
- 11 of the 1066 windows reach +5.3. Seven of them are one event, the walk-in of the full lounge
  clip; three are in 17330545 and one at the desk. That is one per 52 s of app running time (572 s
  in all), not of footage: the app works through a file slower than it plays.
- `wm_live.py --surprise tflite` reads `summary.json` at start and prints the thresholds it uses.

## What it means
- The lounge clip, untouched, holds the highest windows (+10.4 to +13.0 as the man walks in
  close to the camera). A person entering near the lens is as rare to this meter as the
  vanish, so the meter's word can't tell them apart; the unedited clip at the same moment can.
- Run 3 of the lounge clips (`board-live4-lounge-<vanish|original>-run3.*`) used these
  thresholds: the window ending on the vanish read +16.0 ("surprised!") against +4.2 ("hm?")
  unedited; the walk-in read +6.4 and +7.1 ("surprised!" in both).
- First attempt (15:00) failed: earlier runs had leaked NPU buffers (`os._exit`), and every
  clip after the first failed with QNN error 6001/1003. Fixed in `wm_live.py`, board rebooted.
