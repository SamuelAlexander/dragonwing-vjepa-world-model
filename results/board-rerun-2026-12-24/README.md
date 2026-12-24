# The live app as shipped, on the IQ-9075 (2026-12-24)

`scripts/board_rerun.sh results/board-rerun-2026-12-24 /dev/video0`, CPU governor pinned to
`performance` and put back to `schedutil` after. The app's drawing changed on 14 and 15 December
(the colors, the meter), so its frame rates were measured again; models and scoring are the same
as in `results/board-run-2026-12-10.md`. The SoC read 48.3 C just before.

| Run | Encoder, mean | Draw, p50 | End to end | Surprise at the vanish moment |
|---|---|---|---|---|
| panels 1 to 3, file, 180 frames | 61.2 ms | 55.0 ms | 14.4 FPS | |
| panels 1 to 3, MX Brio, 200 frames | 61.0 ms | 59.0 ms | 13.2 FPS | |
| all four, vanish edit, 3 runs | 61.6 to 62.1 ms | 65 ms | 12.6 to 12.7 FPS | +17.8, +14.6, +13.7 |
| all four, original, 3 runs | 61.8 to 62.0 ms | 65 to 66 ms | 12.5 FPS | +5.5, +5.4, +5.2 |
| all four, MX Brio, 250 frames | 62.0 ms | 67.2 ms | 12.2 FPS | |

Each run also wrote its video, which costs time in the loop, as in the 10 December runs. The
videos were not kept.
