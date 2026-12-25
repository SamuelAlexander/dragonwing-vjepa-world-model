# How a world model sees

Four live panels of what Meta's V-JEPA sees, on an NPU. Erase a man mid-stride and surprise reads +10 to +18; on the real clip, +4 to +6.

**Author:** Samuel Alexander  
**Target:** Qualcomm Dragonwing IQ-9075 EVK  
**Models:** [V-JEPA 2.1 ViT-B](https://github.com/facebookresearch/vjepa2) and [V-JEPA 2 ViT-L](https://github.com/facebookresearch/vjepa2) (Meta, MIT), compiled through Qualcomm AI Hub  
**Difficulty:** Intermediate. Assumes you have deployed one model to this board before  
**Time:** About 1 hour with the compiled models from the release; about 3 hours to compile them yourself  
**Repository:** https://github.com/SamuelAlexander/dragonwing-vjepa-world-model

![The IQ-9075's four panels on an airport lounge clip. A man with an orange bag walks in, we erased him mid-stride, and panel 4 reads surprised at +16.0 where he should have been; on the unedited clip the same moment reads +4.2 (one of six board runs)](images/clip-vanish.gif)

V-JEPA is Meta's family of video models trained without labels: they learn by predicting the missing parts of a video, and along the way they turn every 16x16-pixel tile of a frame into a list of numbers that describes what is there. This guide makes those numbers visible in four live panels and runs the models on the Dragonwing IQ-9075's NPU.

## See it in action

The clip is a fixed camera in an airport lounge. A man with an orange bag walks across the foreground, and at 3.8 seconds he vanishes mid-stride. We made him vanish: the camera never moves, so the empty room is known, and from that frame on his pixels are replaced with it. Inside the model's view only his pixels change, so the unedited clip is the control. The pictures and numbers in this section come from PyTorch on a computer; the board's own run of the same clips is under Panel 4 below.

![Three moments of the vanish clip in the 2x2 explainer: the man tracked by panel 3, the frame after he vanishes with panel 4 hot where he was, and a second later](images/lounge-strip.jpg)

Panel 4 is the model's surprise. Just before the edit it has settled back to calm. A quarter of a second after the vanish it reads +16, sixteen standard deviations above its usual level, and the map lights up along the path where the man should have been.

![Surprise over time for the original clip and the edited one, one row each, with the meter's words behind the lines: red where it reads "surprised!", amber where it reads "hm?". Both peak near +9 when the man walks into view; only the edited clip spikes again, to +16, right after he vanishes](images/surprise-lounge.png)

The top row is the unedited clip. It has one bump too: at 2.9 seconds, when the man first walks in from the edge of the picture, both clips reach about +9. That is the honest version of this demo. Surprise is prediction error, not a physics detector. A person stepping in from outside the frame is something the model could not have predicted either, it just isn't impossible.

## How this works

Two ideas explain everything on screen.

**1. An embedding is a list of numbers that stands for meaning.** V-JEPA cuts each frame into 16x16-pixel tiles and turns every tile into 768 numbers. Tiles that mean similar things get similar numbers, wherever they are in the picture and whatever color they are. Panels 2 and 3 are two ways of looking at those numbers.

**2. Predict meaning, not pixels.** Most video models learn by redrawing missing pixels. V-JEPA (Joint-Embedding Predictive Architecture) hides parts of a video and predicts the *embeddings* of the hidden parts instead. It doesn't waste effort on the exact pattern of a carpet; it has to get what is where, and what moves how. Panel 4 shows the model the last moment of video, asks it for the embeddings of the next few frames, and measures how wrong it was.

```mermaid
flowchart TB
    A[camera frame<br/>1920x1080] --> B[4:3 crop, resized<br/>to 512x384]
    B --> D[1 Tiles<br/>the 16x16 pixel tiles]
    B --> C[V-JEPA 2.1 ViT-B<br/>NPU core 0]
    C -->|32x24 tiles x 768 numbers| E[2 Meaning map<br/>3 PCA axes as color]
    C -->|32x24 tiles x 768 numbers| F[3 Find it again<br/>cosine similarity<br/>to the picked tile]
    B -->|"8 frames<br/>(every second frame),<br/>resized to 256x256"| G[V-JEPA 2 ViT-L<br/>encoder + predictor<br/>NPU core 1]
    G -->|predicted vs actual<br/>embeddings| H[4 Surprise]
```

Here are the four panels one at a time, cut from the same board recordings, then all four live from a USB camera:

![The four panels one at a time on the IQ-9075: the 32x24 tiles, the meaning map with the man in one color, a picked tile lighting up everything like it, the surprise map, then all four live from an MX Brio webcam](images/clip-panels.gif)

These clips, the one at the top and the board pictures under Panel 4 are the board's own recordings, made before the app got its current colors and lighter drawing, so the status bar in them shows about 10 FPS. `scripts/restyle_recording.py` repaints their panel numbers, pick marks and meter in the style the app draws now; the meter's levels and states are read from each recorded frame and left as the board showed them. Step 3 has the current frame rates and shows how to record your own.

### Panel 1: tiles

![Panel 1 on a basketball clip: a 32x24 grid over the frame and five tiles magnified to show the 16x16 pixels the model receives](images/panel-tiles.jpg)

The model never sees a picture. At 512x384 it sees 768 tiles, 32 across and 24 down; each covers 45x45 pixels of the 1080p frame. The strip along the bottom magnifies five of them. Anything smaller than a tile, like the ball's seams, is folded into that tile's numbers: the model can't separate or locate it.

### Panel 2: meaning map

![Panel 2 on a basketball game: the players run and the camera pans, and every player keeps the same color, apart from the crowd and the roof (PyTorch on a computer)](images/clip-meaning.gif)

Each tile's 768 numbers are squeezed onto the three directions in which the clip's tiles differ the most (principal component analysis), and those three become red, green and blue. The directions are fitted once per clip, so a color means the same thing in every frame; live, they are fitted on the first 16 frames. Every player comes out one color, apart from the crowd, the floor and the roof. No labels were involved: this is how the model's numbers happen to be arranged.

### Panel 3: find it again

![Panel 3 on the same game: a tile picked on a player's jersey, and the other players light up as they run (PyTorch on a computer)](images/clip-find.gif)

Pick one tile and compare its numbers with every other tile's (cosine similarity). The ring follows the best match from frame to frame. Pick a jersey and the other players light up; pick the man in the lounge and the seated passengers do. When he vanishes, the ring loses him and drifts to the nearest thing that means something similar.

### Panel 4: surprise

Panel 4 uses a different model, V-JEPA 2 ViT-L. The 2.1 ViT-B that draws panels 1 to 3 was trained to predict the features of a far bigger teacher model, so its prediction error would not measure its own surprise; V-JEPA 2 ViT-L predicts its own features.

For the numbers in "See it in action", made with PyTorch on a computer, V-JEPA 2 ViT-L looks at 16 frames, every second frame of the last 1.3 seconds. Its encoder reads the first 12, its predictor guesses the embeddings of the last 4, and the per-tile error against what actually came is the surprise map. The meter compares each window with the clip's usual error (for the edit, the unedited clip's), in standard deviations (median-based, so one spike doesn't move the baseline): calm under +4, "hm?" from +4, "surprised!" from +8. Those thresholds come from ordinary footage, where nothing in two clips (21 seconds of a desk, 12 of a basketball game) went over +2.4. Fast motion alone doesn't set it off:

![A basketball game beside panel 4: a player dunks, the camera pans, and the meter stays calm (PyTorch on a computer)](images/clip-calm.gif)

On the board, panel 4 uses a shorter window so it keeps up: 8 frames, every second frame of the last 0.6 seconds. The encoder reads the first 6 and the predictor guesses the last 2. Its baseline is every window seen so far rather than the whole clip, so the first few seconds score higher. Both graphs run on the second NPU core in 509 ms, so the meter updates about twice a second while the first core encodes every frame for panels 1 to 3.

The meter's words on the board come from the board's own scores. We ran nine untouched clips through it (1066 windows of a desk, a basketball game and seven stock clips of people in airports, stations and other public places) and set "hm?" at the 95th percentile, +2.3, and "surprised!" at the 99th, +5.3. Eleven of the 1066 windows reach "surprised!", and seven of those are the lounge man walking by close to the camera in the full, untouched clip.

![Every scored window of the nine untouched clips as a dot, one row per clip, with the hm? and surprised! bands. Most sit near zero; seven of the eleven in the red band are the lounge man walking by](images/chart-thresholds.png)

From a live camera the app keeps about 12 frames a second, so the same 8 frames cover a little over a second instead of 0.6 seconds: treat these thresholds, which come from files, as a starting point there.

We ran both lounge clips six times on the board. For the window that takes in the vanish the meter read +10.3 to +17.8, against +4.2 to +6.3 for the unedited clip at the same moment. In four of the six runs the unedited clip also crossed "surprised!" (+5.3) at that moment, though well below the edit. The first run used an earlier version of the edit, with a flaw later in the clip that the scored window doesn't reach.

![The score at the vanish in six board runs, the unedited clip against the edit. The edit is higher in every run, by 4 to 12 points](images/chart-six-runs.png)

The runs differ because each window is picked while the one before it is still being scored, so its frames depend on timing and each run scores slightly different ones. Those windows also set the baseline, so even the same frames can score differently. Here is the third December 10 run, half a second after the vanish:

![Two 2x2 explainers rendered on the IQ-9075 at the same frame, half a second after the vanish, from the same run (+16.0 against +4.2). Left, the edit: panel 4 reads "surprised!" and its map is hottest where the man was walking. Right, the unedited clip: he is still there, and panel 4 reads "hm?" with the heat on his body and bag](images/board-vanish.jpg)

The man walking in scored +6.1 to +10.6 in the edit and +7.1 to +10.1 in the original, so on the board the walk-in reads "surprised!" too. The meter says something unusual happened; the unedited clip is what tells you the vanish is the bigger surprise.

![A false alarm, recorded on the board: nothing in this clip is edited, the man only walks into view, and panel 4 reads surprised! at +7.1](images/clip-walkin.gif)

**Is this real intuitive physics, or just "big pixel change"?** IntPhys (Riochet et al., 2018) renders each scene four times with the same background, objects and lighting: twice where physics holds and twice where an object vanishes, changes shape or teleports. Only the physics differs, so only a model that expects objects to persist can tell them apart.

Here is one IntPhys scene, scored the way the renders above were: PyTorch on the computer, the 16-frame window, 12 frames in and 4 predicted. The numbers are the raw prediction error (the mean per-tile L1 distance between predicted and actual embeddings), not standard deviations. A ball that pops into existence in the middle of an empty plain gives the highest error in the scene (0.635). A ball rolling in from the edge, which is perfectly possible, scores almost as high (0.620): the same "nobody could have predicted that" as the man walking into the lounge. And a ball that silently vanishes barely moves the line.

![IntPhys object-permanence scene 07 playing as four renders of an empty plain, with the prediction error drawing underneath. Nothing happening stays flat at 0.557, a ball rolling through reaches 0.620, a ball appearing from nowhere reaches 0.635, and a ball that rolls in and vanishes follows the rolling-through line and barely moves at the vanish](images/intphys-o1-07.gif)

Across the first 10 object-permanence scenes, though, these settings did no better than a coin: the two impossible renders out-scored the two possible ones in 4 of 10 scenes on average error, and in 18 of 40 possible-impossible pairs. Seven of those ten scenes hide the event behind a wall, and IntPhys objects are often smaller than one 16x16-pixel tile at the model's 256x256 input. Meta's intuitive-physics paper (Garrido et al., 2025) scores this benchmark differently: it slides the window along the whole clip two frames at a time, tries four context lengths and keeps the best guess for each window. Run that way, the impossible pair out-scored the possible pair in 7 of 10 scenes on average error, but in only 19 of 40 single pairs, and 7 or more of 10 is what a coin gives about one time in six. Ten scenes are too few to call it either way:

![Ten IntPhys scenes under both scorings, as the error on the impossible renders minus the possible ones. Four of ten are above zero with our settings, seven of ten with the paper's, and most sit close to zero](images/chart-intphys.png)

Panel 4 is better read as "the model didn't see that coming" than as a physics test.

## Before you start

| Hardware | Notes |
|---|---|
| Dragonwing IQ-9075 EVK | Ubuntu, set up per [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device) |
| A monitor, keyboard and mouse | For the live view; a click picks the tile for panel 3 |
| A USB webcam | Optional. Any video file works; we used a Logitech MX Brio |

| Software | Version |
|---|---|
| A computer with Python 3.10 and about 5 GB free | OpenCV 4.13.0.92 and NumPy 2.2.6, to cut the test clip; the compiled models are 3.4 GB |
| On the board: about 6 GB free | The models (3.4 GB), the NPU graphs the app prepares and keeps (1.7 GB) and a Python environment (0.3 GB) |
| To compile the models yourself (Step 2): about 20 GB free and a [Qualcomm AI Hub](https://aihub.qualcomm.com) account | Free; the two checkpoints are 1.7 GB and 5.1 GB. qai-hub 0.53.0, PyTorch 2.11.0 (CPU or Apple GPU), einops 0.8.2, timm 1.0.31, safetensors 0.8.0 |
| On the board: LiteRT (`ai-edge-litert`) and the QNN TFLite delegate | 2.1.6 from pip; the delegate from QAIRT 2.46 at `/usr/lib/libQnnTFLiteDelegate.so` |

## Step 1: get the code, the models and the clip

Clone this repository and download the three compiled models from its release, with the PyTorch outputs the board checks compare against. The script checks every file against its SHA-256 and puts it in `models/` or `results/export/`:

```bash
git clone https://github.com/SamuelAlexander/dragonwing-vjepa-world-model.git
cd dragonwing-vjepa-world-model
scripts/fetch_models.sh
```

To build the models from Meta's checkpoints instead, skip `fetch_models.sh` and follow Step 2 once you have the clip.

The lounge clip is [Pexels video 14936152](https://www.pexels.com/video/14936152/). Download it in 1080p and save it as `~/Downloads/pexels_14936152.mp4` (Pexels names it after its size and frame rate), then let `scripts/make_vanish.py` cut the 7.5 seconds used here and make the edited copy. It writes `test-data/lounge-original.mp4`, `test-data/lounge-vanish.mp4` and a mask picture to check the edit.

![The original clip and the edited one side by side, in step. The man walks in both until he vanishes from the right one, and the room behind him is filled in](images/clip-edit.gif)

```bash
python3.10 -m venv venv
venv/bin/pip install opencv-python==4.13.0.92 numpy==2.2.6
venv/bin/python scripts/make_vanish.py ~/Downloads/pexels_14936152.mp4 test-data/lounge --at 292 --start 200 --min-y 0
```

## Step 2 (optional): compile the models yourself

Skip this step if `fetch_models.sh` downloaded the models. Otherwise add the export packages to the environment, get Meta's code and the two checkpoints, and sign in to AI Hub (the token is on your AI Hub account page):

```bash
venv/bin/pip install torch==2.11.0 qai-hub==0.53.0 einops==0.8.2 timm==1.0.31 safetensors==0.8.0
git clone https://github.com/facebookresearch/vjepa2.git third_party/vjepa2
curl -L --create-dirs -o models/vjepa2_1_vitb_dist_vitG_384.pt https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt
curl -L --create-dirs -o models/vjepa2_vitl.pt https://dl.fbaipublicfiles.com/vjepa2/vitl.pt
venv/bin/qai-hub configure --api_token YOUR_TOKEN
```

The 2.1 checkpoint is a vision transformer with two twists the NPU compiler doesn't like: a 3D patch embedding and RoPE, which rotates pairs of numbers by an angle that depends on the tile's position. `scripts/export_vitb.py` rewrites both into ordinary operations for a fixed input size and folds the color normalization into the first layer. `verify` checks the rewrite against the original in PyTorch and saves the original's output on one test frame as a reference; `compile` sends it to AI Hub and prints a job id; `check` downloads the compiled model into `models/`, profiles it and runs the test frame on an AI Hub device:

```bash
venv/bin/python scripts/export_vitb.py verify --size 512x384 --video test-data/lounge-original.mp4
venv/bin/python scripts/export_vitb.py compile --size 512x384 --video test-data/lounge-original.mp4
venv/bin/python scripts/export_vitb.py check --size 512x384 --video test-data/lounge-original.mp4 --compile-job JOB_ID
```

On AI Hub all 600 layers land on the NPU, and on AI Hub's own IQ-9075 the compiled model's output matches PyTorch at a mean per-tile cosine similarity of 0.9997 (lowest tile 0.996). AI Hub profiled it at 46 ms for 512x384 and 24 ms for 384x288, for comparison only; the board's own numbers come in Step 3. To try the smaller input too, run the same three commands with `--size 384x288`; it adds `vjepa21_vitb_img_384x288_float.tflite` (402 MB).

Panel 4's model goes the same way, split into two graphs: `target` encodes the whole 8-frame window, `ctxpred` encodes the first 6 frames and predicts the rest. The app compares the two outputs tile by tile:

![The eight frames of a real window. ctxpred reads the first six and predicts the tiles of the last two, target encodes all eight as they came, and the difference per tile is the surprise map before the app subtracts each tile's usual error](images/two-graphs.jpg)

Compile both:

```bash
venv/bin/python scripts/export_surprise.py verify
venv/bin/python scripts/export_surprise.py compile --graph target
venv/bin/python scripts/export_surprise.py compile --graph ctxpred
venv/bin/python scripts/export_surprise.py check --graph target --compile-job TARGET_JOB_ID
venv/bin/python scripts/export_surprise.py check --graph ctxpred --compile-job CTXPRED_JOB_ID
```

Every layer of both lands on the NPU (1205 in `target`, 1798 in `ctxpred`). You end with three models in `models/`: `vjepa21_vitb_img_512x384_float.tflite` (404 MB), `vjepa2_vitl_target_nf8c3s2_float.tflite` (1.4 GB) and `vjepa2_vitl_ctxpred_nf8c3s2_float.tflite` (1.5 GB).

## Step 3: run it on the board

Copy the repository to the board, with the three models in `models/`, the clips in `test-data/` and the references in `results/export/`, and leave out the checkpoints:

```bash
rsync -a --exclude 'models/*.pt' --exclude third_party --exclude venv ./ ubuntu@ubuntu.local:dragonwing-vjepa-world-model/
```

On the board, make a virtual environment with the four packages the scripts need:

```bash
cd ~/dragonwing-vjepa-world-model
python3 -m venv venv
venv/bin/pip install -r requirements-board.txt
```

First check that the NPU gives the same answer as PyTorch, and how fast it is. `scripts/bench.py` runs the model on 8 CPU threads, on the NPU at its default clock and on the NPU with `htp_performance_mode "1"`, compares every tile with a PyTorch reference made on the same frame, and appends a row per run to `results/bench_log.csv`. Pin the CPU governor first so the numbers are repeatable:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
venv/bin/python scripts/bench.py
```

```text
cpu8         mean   765.14 ms  p50   763.41  p90   776.28  first   1036 ms  cos 1.00000 (min 1.00000)
npu-default  mean    87.84 ms  p50    87.91  p90    87.99  first  22888 ms  cos 0.99973 (min 0.99620)
npu-burst    mean    62.86 ms  p50    62.99  p90    63.12  first  22930 ms  cos 0.99973 (min 0.99620)
```

![Encoder time per frame on the IQ-9075: 765 ms on eight CPU threads, 87.8 ms on the NPU at its default clock, 62.9 ms with performance mode](images/chart-bench.png)

The NPU is 12 times faster than the CPU and agrees with PyTorch to a cosine similarity of 0.9997. The first NPU run in a process takes about 23 s while the delegate prepares the graph; the live app keeps prepared graphs in `cache/qnn`, so it waits only once.

This times panel 4's two graphs on NPU core 1 and checks them against PyTorch:

```bash
venv/bin/python scripts/bench_surprise.py --core 1 --perf burst --runs 20
```

If you compiled the 384x288 encoder, time it too:

```bash
venv/bin/python scripts/bench.py --size 384x288 --configs npu-default,npu-burst
```

Then run the explainer on a video file, or on the webcam with `--display` to click tiles yourself. `v4l2-ctl --list-devices` shows which `/dev/video` node is your webcam, and `--display` needs the board's desktop (`DISPLAY=:0` if you start it over SSH):

```bash
venv/bin/python scripts/wm_live.py --source test-data/lounge-vanish.mp4 --perf burst --out results/lounge.mp4
venv/bin/python scripts/wm_live.py --source /dev/video2 --perf burst --display
```

Writing the video and without a display, the file runs at 14.4 FPS end to end and the MX Brio at 13.2 FPS. The encoder takes about 61 ms on NPU core 0 and runs ahead of the drawing, which takes 55 ms on the CPU.

Add `--surprise tflite` to switch on panel 4. It scores a new window on NPU core 1 whenever the last one is done:

```bash
venv/bin/python scripts/wm_live.py --source test-data/lounge-vanish.mp4 --perf burst --surprise tflite --out results/lounge-4.mp4
```

With all four panels the app runs at 12.5 to 12.7 FPS from the file and 12.2 FPS from the MX Brio; the surprise map adds 10 ms of drawing on the CPU. The first start takes about two minutes while the delegate prepares the surprise graphs, and it caches them in `cache/qnn`, so later starts take 3 seconds. From a webcam it looks like this (recorded at 9.7 FPS, before the drawing got faster):

![All four panels from the MX Brio on a quiet room, recorded on the board and played at the speed it ran: panel 4 waits for its first scores, then its meter reads calm](images/clip-live.gif)

There is a second layout for a big screen: `--layout dashboard` shows a single panel large, with the picked tile, the last seconds of surprise and the timings beside it. From the 2x2 grid with `--display`, keys 1 to 4 open a panel this way and 0 returns to the grid.

![The dashboard layout on the edited lounge clip: tiles, meaning map, find it again and surprise in turn, each large with a side rail (drawn on a computer from the PyTorch models)](images/clip-dashboard.gif)

The app already draws in the style of the clips above. To record the lounge runs the way they were made here, add the 2x2 layout, the tile we picked and a log of every score:

```bash
venv/bin/python scripts/wm_live.py --source test-data/lounge-vanish.mp4 --perf burst --surprise tflite \
  --layout grid --pick 0.76,0.40 --out results/board-live4-lounge-vanish.mp4 --log results/board-live4-lounge-vanish.json
```

Your scores will differ a little from ours, as the six runs above do.

> Gotcha: `opencv-python` 5.0 on the board crashes when it opens an `avc1` video writer, so the app writes `mp4v` files there.

The meter's thresholds come from `results/thresholds/summary.json`. To set them for your own camera, let the app watch ordinary activity for about five minutes, turn its log into thresholds and put them in place of ours:

```bash
venv/bin/python scripts/wm_live.py --source /dev/video2 --perf burst --surprise tflite --max-frames 3600 --log results/my-camera/room.json
venv/bin/python scripts/thresholds.py results/my-camera
cp results/my-camera/summary.json results/thresholds/summary.json
```

> Gotcha: stop the app with `q`, Ctrl+C or a plain `kill`, which all close the NPU delegate before exiting; never `kill -9`. The delegate frees its buffers on the DSP only when the process closes it. A process that skips that leaves its graphs mapped. After a string of such runs their memory was still held, and new graphs failed with `Error 6001` until we rebooted the board.

## Results

All on the IQ-9075, CPU governor on `performance`, 50 timed runs after 5 warm-ups unless noted. The live rates come from the median time per frame, writing the video and with no display attached.

| What | Input | Where | Time or rate |
|---|---|---|---|
| V-JEPA 2.1 ViT-B encoder | 512x384, 32x24 tiles | CPU, 8 threads | 765 ms |
| V-JEPA 2.1 ViT-B encoder | 512x384, 32x24 tiles | NPU, default clock | 87.8 ms |
| V-JEPA 2.1 ViT-B encoder | 512x384, 32x24 tiles | NPU, `htp_performance_mode "1"` | 62.9 ms |
| V-JEPA 2.1 ViT-B encoder | 384x288, 24x18 tiles | NPU, `htp_performance_mode "1"` | 28.5 ms |
| Surprise, per window (V-JEPA 2 ViT-L, 8 frames) | 256x256 | NPU core 1, `htp_performance_mode "1"`, 20 runs | 509 ms |
| Live explainer, panels 1 to 3, end to end (a 180-frame file, a 200-frame camera run) | 1080p file / MX Brio | NPU core 0 and CPU | 14.4 / 13.2 FPS |
| Live explainer, all four panels, end to end (six runs of a 180-frame file, a 250-frame camera run) | 1080p file / MX Brio | NPU cores 0 and 1, and CPU | 12.5 to 12.7 / 12.2 FPS |

The encoder's output matches PyTorch at a mean per-tile cosine similarity of 0.9997 at both sizes. The surprise map the two surprise graphs give on the board correlates with PyTorch's at 0.990 per tile. Inside the live app a surprise window takes 499 ms, against 509 ms in the benchmark.

![How the board shares the work with all four panels on: the encoder on NPU core 0, the drawing on the CPU and the surprise window on NPU core 1 overlap, so a new frame comes out every 82 ms although each takes 129 ms to encode and draw](images/chart-live.png)

## Limits

- **Busy scenes come out blotchy.** On shelves full of small objects the meaning map breaks into patches, because many objects are smaller than one tile. Higher input resolution helps less than you'd hope: 768x576 was noisier than 512x384 in our tests.
- **Surprise is not a physics detector.** Anything the model couldn't predict raises it, including a person walking in from the edge of the frame (+9 in PyTorch on the 7.5-second lounge clip).
- **On the board, the meter's word can't tell a vanish from a walk-in.** Its thresholds are percentiles of the board's scores on untouched footage, and a person stepping close to the camera is rare there too: in the full 16-second lounge clip, untouched, his walk past the camera reached +13.0, inside the vanish's own range. Compare against an unedited run of the same scene, as above, before reading anything into the word.
- **Framing matters for surprise.** A jump cut in a desk clip scored +18 and +14 in the two windows that straddle it, with the crop centered on the person (PyTorch on the computer, 16-frame window). An earlier run with an off-center crop, which we didn't keep, scored far lower: keep the subject in the middle of the 4:3 crop.

![A desk clip with a piece cut out: the man is suddenly in a new position, and panel 4 reads surprised! at +18.0 (PyTorch on a computer)](images/clip-jumpcut.gif)

## Credits

- V-JEPA 2 and V-JEPA 2.1: Meta FAIR, [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2), MIT. The compiled models in the release are derived from them and keep that license (`LICENSES.md` in the release).
- IntPhys: Riochet et al., [intphys.cognitive-ml.fr](https://intphys.cognitive-ml.fr), CC BY 4.0.
- Airport lounge and basketball clips: [Pexels](https://www.pexels.com/license/), Pexels license.
- Montserrat: Julieta Ulanovsky and contributors, SIL Open Font License 1.1.

## License

The code in this repository is Apache-2.0. Models, datasets and fonts keep their own licenses.
