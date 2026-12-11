# Experimental quality-first tracking

The original tutorial baseline and the checkpoint tag are preserved. The new
`robust` mode samples at approximately 15 FPS by default, uses 1280-pixel detector input and
starts with batches of four. This is an experimental engineering extension, not
a claim of improved detection accuracy or recognised player identities.

## Run and verify

```powershell
.\run_robust.ps1 -Video "C:\path\game.mp4" -Output "results\new_game" -Team1 "white shirt" -Team2 "blue shirt"
```

The output folder must not exist. The launcher runs inference and independently
decodes/verifies the final video. No API keys or new models are needed beyond the
existing model downloads and cached FashionCLIP. See `CHECKPOINT.md` for complete
asset recovery and `BASELINE_SETUP.md` for installation.

Advanced invocation:

```powershell
.\.venv\Scripts\python.exe stream_video.py input_videos/video_1.mp4 --tracking-mode robust --output-folder results/check --image-size 1280 --batch-size 4 --cpu-threads 8 --team-2 "dark blue shirt"
.\.venv\Scripts\python.exe verify_stream_output.py results/check
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe verify_tracking_upgrade.py
```

`--max-source-frames` limits a test; `--start-frame` selects a source excerpt and
preserves the audio offset. `--full-precision` disables FP16 for verification.
Use `--sample-fps 15` (the default) or `--full-rate` to explicitly analyse every
source frame. The PowerShell equivalents are `-SampleFps 15` and `-FullRate`.
Sampling uses a fixed integer stride; 59.940 FPS input becomes 14.985 FPS with
its original duration and audio. Tracker timeouts use the analysis rate or
original timestamps, never the source rate applied to sampled indices.
`--possession-mode current|revised` selects the displayed/exported method;
both are recorded on identical evidence. The default remains `current` because
the revised method failed a consecutive-frame regression check.
See [POSSESSION_REVISION.md](POSSESSION_REVISION.md) for validation and limitations.
Existing invocations without `--tracking-mode robust` retain the legacy sampled
runner and original defaults. Use a new output directory for every comparison.

## Actual audit and implementation

Both detection weights are custom YOLOv5l6u models (86,024,876 parameters each),
with Ball, Player, Ref and other classes. The court model is YOLOv8x-pose. The
existing player tracker was discarding detections below .5 before ByteTrack and
feeding non-player classes to its class-agnostic association. The ball path chose
one maximum-confidence box and then applied a fixed pixel displacement gate.
There was no ball motion model or player appearance recovery. FashionCLIP forced
every crop into one of two teams and cleared its cache periodically.

The new path filters player classes first, supplies low-confidence candidates to
ByteTrack, and uses observed detections plus short predictions. Persistent IDs are
separate from raw ByteTrack IDs. Appearance features and jersey histograms support
conservative same-shot recovery. Similar candidates abstain; no cross-cut or
jersey-number recognition is claimed. A recovered ID is detached from its former
raw tracker ID. Tracks, features and histories expire; no full-resolution video
history is retained.

Ball candidates are ranked by confidence, motion, shape, relative size and recent
appearance. Detected graphics and clipped edge fragments are excluded. Two
consistent strong conflicting observations replace a stale motion hypothesis;
even one such conflict suppresses its prediction. Head-region persistence is a soft penalty, not an anatomical head
detector. A basketball held near a player's head can still be penalised, and an
isolated head can still pass the filter. Prediction lasts at most .2 seconds and
expires earlier with excessive covariance. Dotted amber markers are predictions;
solid green markers are detector observations. Predicted-only balls or players
cannot establish possession. Possession scores remain heuristic.

The new render preserves source dimensions, replaces the old debug footer with a
small experimental status strip, and places compact labels away from the ball
and other labels. Missing labels in crowded frames are intentionally suppressed.
The legacy render is unchanged. No analytics dashboard exists yet.

Court mapping and movement statistics remain outside this runner. The tutorial
homography lacks robust quality checks; its distance calculation has an arbitrary
0.4 multiplier and bridges observation gaps. Those values must not be presented as
validated physical measurements. No passes, speeds, distance or match totals are
introduced by this upgrade.

## Hardware use and output contract

Detector batches run on CUDA while bounded background decoding and encoding run
on CPU. The same FashionCLIP image features supply team and identity evidence;
text embeddings are computed once. Crop inference is limited to reacquisition
attempts. Batch/prefetch sizes decrease under memory pressure; resolution and
source frame rate never decrease automatically. Batch-1 exhaustion fails clearly
and retains partial diagnostics. The approximate memory reserves cannot control
memory consumed by other applications.

Schema 3 traces introduced source frame indices/timestamps and `raw_track_id`,
`identity_status`, `observed`, team uncertainty, referee detections, all ball
candidates and observed/predicted/lost ball state. `track_id` is the persistent
same-shot identity used by possession. `ball_filtered` contains only observations;
`ball_display` may be predicted and then has null detector confidence. Existing
schema 1/2 readers are unchanged; the streaming verifier supports 2, 3 and the
new schema 4 possession comparison/timeline contract.

Video timestamps currently assume constant frame rate, as do the supplied MP4s.
Variable-frame-rate footage requires a separate timestamp-aware decoder before
physical movement measurements are supported.

Outputs include one H.264/AAC video, three representative images, incremental
JSONL evidence, progress, resource samples, settings and a verification report.
`video.partial.mp4` remains until verification; it can then be removed to avoid a
duplicate large video. Output statistics are predictions, never ground truth.

## Acceptance and limitations

The short verification matrix compares CPU threads 4/8/16, image sizes 640/960/1280
and FP16/FP32, including decoding, tracking, classification and encoding. Numerical
agreement is not accuracy. Different input resolutions must not be confused with
tracking-only gains. Source examples are already inspected regression footage,
not an untouched research test set.

Ball precision/recall, head false positives, identity switches and incorrect merges
require reviewed ball/player annotations. `evaluate_tracking_regression.py` scores
five deliberately selected portrait frames against coarse assistant-reviewed ball
centers and head regions. This is a targeted development regression, not independent
research evidence. No dense identity annotation is available. Missing labels leave these metrics null
and release status experimental. Promotion requires fewer reviewed head errors
and identity switches without more than a five-percentage-point recall decrease.
No result is promoted simply because it draws smoother tracks or more labels.

The conservative scene guard detects discontinuities, not replays, slow motion or
live play. Close-up ownership is suppressed heuristically; false ball observations
can still occur. Persistent IDs can still fragment or match incorrectly, especially
with similar jerseys and occlusion. Additional training is justified only after
annotated failures distinguish detector errors from association errors.
