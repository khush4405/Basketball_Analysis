# Longer basketball videos

`stream_video.py` is a separate, memory-conscious path for longer broadcast videos.
It reuses the tutorial player/ball models, ByteTrack, FashionCLIP and the existing
confidence-aware possession estimator. It does not replace the short-clip baseline.

## Running it

```powershell
.\.venv\Scripts\python.exe stream_video.py "C:\path\to\video.mp4" --output-folder results/new_game --sample-fps 15 --team-1 "white shirt" --team-2 "blue shirt"
```

The output folder must be new. The default analyses the full source duration;
`--max-source-frames 1800` limits a smoke test to a source-frame prefix. `--device cpu`
is supported but full highlight processing is intended for the configured CUDA GPU.
The extra encoder dependency is pinned as `imageio-ffmpeg==0.6.0` in the Windows
requirements; it supplies FFmpeg locally without needing a system installation.

The runner decodes source frames sequentially and selects every Nth frame, with
N = ceil(source FPS / requested sample FPS). Therefore a 59.94006 FPS video analysed
at a requested 15 FPS uses every fourth source frame and an actual 14.985015 FPS
analysis/output timebase. It preserves real-time running speed, rather than making
the selected frames play faster. Reduced sampling loses motion detail and can miss
brief ball observations or fast passes. It is not directly comparable with a full-
rate baseline accuracy experiment.

One selected frame is held for detection, classification and rendering. Compact
tracking/ownership state is retained between frames; full-resolution history and
YOLO result lists are not accumulated. The trace is written incrementally to disk.
The player and ball detectors use 640-pixel input and FP16 on CUDA. FashionCLIP
classification uses the selected device and caches per-track team assignments,
refreshing every 50 analysed frames and at detected hard cuts. The court model,
physical speed mapping and tutorial event counters are not run in this mode.

The original motion gate uses distance per source-frame gap, so subsampling does
not accidentally apply a one-source-frame threshold to a four-source-frame jump.
Online display uses observed surviving ball boxes only. There is no future-frame
interpolation. Missing-ball possession carry uses the same original seconds-based
estimator, now exposed through an incremental iterator. Before full processing,
all 733 saved decisions across four previous clips matched the refactored estimator
exactly, and the complete 65-test suite passed.

## Output files

- `annotated.mp4`: H.264 video with original source audio if present (AAC output).
  An information panel is added below the source image, leaving the court visible.
- `analysis.jsonl`: selected-frame detections and enhanced ownership predictions,
  with `frame_index`, original `source_frame_index`, source-relative timestamp,
  detected scene boundaries and scene ID. Schema version 2 contains the enhanced
  method only; the existing three-method benchmark importer is for version 1
  short-clip traces, not these sampled files.
- `summary.json`: duration, source and output timebases, settings, counts, heuristic
  prediction coverage, processing/resource observations and limitations.
- `frames/`: three representative annotated images rather than hundreds of outputs.
- `progress.json`: current completion status, updated every 100 analysed frames.

An intermediate `video.partial.mp4` is produced while encoding. After full success,
audio is packaged into `annotated.mp4`. The partial video should be discarded only
after the final file is independently checked. A failure leaves partial data for
diagnosis and never declares the result complete. The runner refuses to overwrite
existing result folders.

Tracking IDs reset into a new unique namespace at detected hard cuts. They are not
recognized player identities and do not link players across camera cuts. The existing
conservative cut heuristic can miss transitions; intros, replays, slow motion and
graphics are not independently identified or excluded. No validated pass counts,
shot scoring, physical court measurements, or research accuracy are claimed.

## Current input

The user-supplied Warriors/Timberwolves highlights file contains 54,948 frames at
59.94006 FPS (1280 × 720), covering 916.7158 seconds. Full processing selects 13,737
frames at 14.985015 FPS. Source and output durations are exactly equal in the planned
timebases because the source frame count is divisible by four. Results are stored
under `results/warriors_timberwolves/`.

The preliminary 30.03-second GPU smoke test processed 450 selected frames, decoded
all of them successfully, and verified H.264 video with AAC audio. It used about
1.51 GiB sampled process RAM and 1,240 MiB peak reserved CUDA memory. Full-run
measurements and validation must be checked separately after completion.

The complete run is now validated: 13,737 decoded output frames, unchanged full
duration, decodable AAC audio and three representative images. Sampled process RAM
peaked at 2.25 GiB; reserved CUDA memory peaked at 1,240 MiB. The complete suite now
passes 66 tests. Audio packaging was corrected to cap audio by the video duration
without shortening the video when an audio stream ends slightly early. Results and
limitations are linked from `results/warriors_timberwolves/README.md`.
