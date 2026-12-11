# YouTube tutorial baseline

For the confidence-aware possession mode added on 25 October, see [PROGRESS.md](PROGRESS.md).
The default `run_demo.ps1` command still selects the tutorial baseline.

This is the original **Code In a Jiffy / Abdullah Tarek** basketball framework:

- Video: https://www.youtube.com/watch?v=QqVahw9tBfw
- Source: https://github.com/abdullahtarek/basketball_analysis
- Original revision: `197eef8ad7dc0b4daeeaa2086275aeaca8fbb8eb`
- Local tag: `tutorial-baseline` (the untouched upstream code).

The original README and training notebooks are retained. Start here for this laptop.

## Run on this computer

Open PowerShell in `D:\Projects\Mini Project`:

```powershell
.\run_demo.ps1
```

This uses the local Python 3.10 environment, sample `input_videos/video_1.mp4`,
120 frames, batch size 1, and the tutorial's white/dark-blue jersey descriptions.
Python itself is stored in `.python310` inside this project, so this computer's
environment no longer depends on a Python installation in the external uv cache.
Keep `.python310` and `.venv` together with the project. Both are excluded from Git.
The launcher checks that Python works and repairs a broken environment link using
the project runtime, preserving installed packages.
The output is `output_videos/baseline_demo.mp4`. The first uncached run downloads
FashionCLIP from Hugging Face (about 600 MB), in addition to the three YOLO weights.
Subsequent runs use local model files and clip-specific result caches.

For another clip or different jerseys:

```powershell
.\run_demo.ps1 -Video input_videos/video_2.mp4 -MaxFrames 120 -Team1 "white shirt" -Team2 "black shirt"
```

Or invoke the tutorial directly:

```powershell
.\.venv\Scripts\python.exe main.py input_videos/video_1.mp4 --max_frames 120 --batch_size 1 --device 0 --output_video output_videos/baseline_demo.mp4
```

Use `--fresh` after editing analysis code to recompute stubs. Cache identities include
source path/size/modification time, frame limit, team descriptions, and YOLO weights.
Treat cache files as local trusted outputs. Changing FashionCLIP or processing code
requires `--fresh`.

## Installation on another Windows computer

If the project includes `.python310`, run `setup.ps1` directly. Otherwise install
Python 3.10 with the Windows Python launcher first, then run `setup.ps1` in PowerShell.
It checks and, if necessary, repairs or creates `.venv`, installs
CUDA 12.1 PyTorch 2.5.1 / torchvision 0.20.1 and the compatible runtime dependencies,
then downloads the three original Drive weights. A supported NVIDIA GPU and driver
are needed for `--device 0`; use `--device cpu` for a slow CPU run.

The original `requirements.txt` is preserved for provenance. The runtime pins in
`requirements.windows.txt` avoid installing two overlapping OpenCV distributions
and omit Roboflow, which is only needed for training. `setup.ps1` installs the full
verified dependency snapshot from `requirements.windows.lock.txt` after installing
CUDA PyTorch from its official index.
The Python environment and downloaded weights are excluded from Git.

## What is running

1. YOLO player detection and ByteTrack IDs.
2. The tutorial's ball detector, filtering, and interpolation.
3. YOLO court keypoints and homography / tactical minimap.
4. FashionCLIP team assignment from jersey descriptions (on CPU).
5. The tutorial's original possession, pass, and interception heuristics.
6. Annotated video with court map and the tutorial's speed/distance overlays.

## Small setup changes

- Defaults: first 120 frames, detector batch size 1, explicit GPU selection.
- Detector stages load sequentially; detection results and court keypoints are moved
  to CPU to limit GPU memory retention. Team classification uses inference mode.
- Source FPS is used for output and speed calculation instead of fixed 24/30 FPS.
- Two upstream drawers dropped the first frame; both now preserve frame alignment.
- Caches are separated by clip/configuration instead of relying on frame count alone.
- Missing/empty input and output errors are reported explicitly; MP4 output is supported.

Possession, interpolation, team classification, pass/interception rules, and court
geometry remain the upstream methods. These are tutorial outputs, not validated game
statistics. The original ownership containment tie-break, 11-frame confirmation,
unbounded ball interpolation, and empirically scaled speed/distance are retained
and should be documented when we later compare improvements.

## Memory limit and next stage

This baseline **still loads the selected frames into RAM**, matching the tutorial.
Keep the initial 120-frame limit on a 16 GB laptop. `--max_frames 0` processes the
whole video and can exhaust RAM. Full streaming, pass validation, annotation tooling,
and labelled research evaluation are later work. Confidence-aware possession is now
available separately with `run_demo.ps1 -Method enhanced`.

The tutorial uses a 28 x 15 m court model. NBA court dimensions differ; its displayed
speed/distance values should not be treated as calibrated physical measurements.

## Checks

Verified on **23 October 2026** on this computer:

- Python 3.10.22; PyTorch 2.5.1+cu121; CUDA detects the RTX 4060 Laptop GPU.
- All three original YOLO checkpoints and FashionCLIP downloaded and loaded.
- `run_demo.ps1` completed on the real tutorial sample `video_1.mp4`.
- Output: `output_videos/baseline_demo.mp4`, 1280 x 720, **117 frames at 30 FPS**
  (3.9 seconds). All 117 frames were decoded again successfully after saving.
- Rendered frame 60 inspected: player/ball markers, team overlays, court keypoints,
  and tactical minimap are present. Preview: `output_videos/baseline_preview.jpg`.
- Four regression checks passed; installed dependency compatibility check passed.
- Missing-base-Python failure reproduced and automatic recovery through `run_demo.ps1`
  verified, followed by another successful 117-frame output. Recovery log:
  `output_videos/runtime_repair_run.log`.
- Run log: `output_videos/baseline_run.log`.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

These check frame alignment, bounded reading, readable output, preserved FPS, and
invalid/empty video handling. A successful real sample run additionally verifies the
three detector weights, FashionCLIP, tactical projection, rendering, and encoding.
It does not establish possession or event accuracy; that needs the labelled benchmark.
