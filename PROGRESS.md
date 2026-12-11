# Project progress

## Completed: original tutorial baseline

The original tutorial and local Python/GPU setup are documented in
[BASELINE_SETUP.md](BASELINE_SETUP.md). `tutorial-baseline` preserves the upstream code.

## Completed: first possession upgrade — 25 October 2026

Run the new mode:

```powershell
.\run_demo.ps1 -Method enhanced
```

Keep using the tutorial method, or view the temporal-only comparison:

```powershell
.\run_demo.ps1 -Method baseline
.\run_demo.ps1 -Method temporal
```

Each command saves its own video (`enhanced_demo.mp4`, `baseline_demo.mp4`, or
`temporal_demo.mp4`) under `output_videos`. It also saves two files with the same stem:

- `.analysis.jsonl`: one timestamped record per frame, player IDs/teams, raw ball
  detections, filtered detections, displayed positions, baseline-processed positions,
  and predictions from all three methods.
- `.summary.json`: configuration, observation counts, prediction coverage, state
  counts and direct ownership switches. These diagnostics are **not accuracy metrics**.

Frame times use `frame_index / source_fps`, assuming constant frame rate.

### What changed

1. **Real evidence is retained.** Ball detections now preserve YOLO confidence.
   Interpolated positions are marked `observed: false`, with `confidence: null`.
   Old caches without confidence automatically trigger ball detection again once.
2. **Short interpolation only in enhanced mode.** Fill at most 0.3 seconds of missing
   frames, with detections on both ends and no detected camera cut. Do not backfill
   leading gaps, extend trailing detections, or fill long gaps. Orange ball markers
   indicate interpolation; green markers indicate actual detections.
3. **Confidence-aware possession.** Rank candidates by player-size-normalised distance,
   containment and proximity to the player's centre. Reject weak associations and
   ambiguous overlapping players. Confirm an owner over at least 0.2 seconds using
   at least two consistent real observations. Short gaps can separate observations;
   interpolation alone never establishes an owner.
4. **Limited continuity.** Carry an established owner for less than 0.3 seconds while
   the ball is missing or weak, with a decreasing heuristic score. Clear ownership
   on conflicting evidence, a clear separation from players, a disappearing owner,
   or a detected scene boundary. A loose/away ball is `unassigned`, not automatically
   classified as airborne, a pass, or a shot.
5. **Three methods on shared detections.** `baseline` preserves tutorial possession
   and unrestricted interpolation; `temporal` adds short ownership carry to baseline
   predictions; `enhanced` uses confidence and actual observations. Every run computes
   all three. The enhanced state's interpolation is for display, not ownership evidence.

The enhanced mode also resets the original ball-motion filter at detected camera cuts.
The baseline remains unchanged at cuts. These are differences between the pipelines,
not an isolated test of just one scoring term. Existing players, teams and court models
are shared; no model has been retrained for this milestone.

### Configuration and states

Parameters are in `configs/analysis.json`. For a separate experiment, copy that JSON
and pass `--config PATH` to `main.py`. Reusing the detection caches is intentional:
possession and reports are recomputed with the requested settings on every run.

The ball detector still uses the tutorial's 0.5 detection threshold. Lowering only the
possession confidence threshold cannot recover detections already suppressed by YOLO.
Tune settings on development games only once labelled data is available.

| State | Meaning |
|---|---|
| `controlled` | An owner has been confirmed using observed ball evidence. |
| `coasting` | A previously established owner is retained briefly without strong new ball evidence. |
| `unknown` | Confirmation, ambiguity or missing evidence prevents assignment. |
| `unassigned` | A reliable ball detection is away from all valid player boxes. |

Possession scores are uncalibrated heuristics. Baseline and temporal-only predictions
have `confidence: null`; a probability was never produced by those methods.

### Validation

- 35 automated checks cover detector confidence/cache handling, missing observations,
  interpolation bounds, scale changes, overlap, owner changes, dribbling near feet,
  scene resets, timing at 25/30/60 FPS, strict JSON reports and video handling.
- The expanded local verification, resource measurements, and cache/court-detection
  fixes are recorded in [TEST_RESULTS.md](TEST_RESULTS.md). Testing is handled locally;
  the user does not need to run terminal commands.
- Original sample: enhanced mode generates a readable **117-frame, 30 FPS** video.
- Baseline and temporal-only launchers also generate 117-frame videos with aligned
  reports. A second real tutorial clip generates and decodes **120 frames at 30 FPS**.
- On that sample, baseline ownership predictions and processed ball coordinates match
  the saved pre-upgrade reference for every frame.
- Example diagnostics: 43 raw ball detections, 26 surviving the legacy motion filter;
  owner assigned on 45/117 baseline frames, 53/117 temporal-only frames, and 21/117
  enhanced frames. The enhanced method is more conservative. No accuracy gain has
  been established without labels.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Limits and next step

The first milestone is possession inference and evidence reporting. The on-screen
pass/interception counters still use the tutorial's rules on the selected ownership
sequence; they are not validated events. Court geometry, team assignment, player ID
stability and the fixed-pixel ball-motion filter also retain tutorial limitations.
The hard-cut heuristic can miss transitions; it does not identify replays or dead balls.
Processing still loads the selected frames into RAM, so keep the 120-frame default.

Next, create the labelled clip benchmark and map predicted track IDs to annotated
players. Measure accuracy and coverage together, inspect weak/occluded intervals,
then implement and evaluate event validation against labelled passes.

## Completed: benchmark tooling and unlabelled pilot — 25 October 2026

[BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md) documents the new local frame review screen,
annotation schema, identity mapping and evaluation commands. `review_benchmark.ps1`
opens the review tool. All testing and startup were performed directly on this computer.

- Prepared three development clips, 480 frames/16 seconds in total, with frozen traces
  and configuration summaries. All three predictions use the same source evidence.
- Added stable-player annotations, visibility labels, pass timestamps, time-bounded
  track mappings, atomic saves, backups and stale-edit protection.
- Added possession accuracy/F1/coverage, visibility subsets, confidence/coverage points,
  an explicitly defined unsupported-switch rate and one-to-one pass evaluation.
- All 51 automated checks pass. Browser testing exercised real footage navigation
  and complete annotation/save/reload/scoring on a separate fictional fixture.

The real pilot remains unlabelled and evaluation correctly reports `awaiting_annotations`.
This completes the tooling, not the independent labelled benchmark. The 20-clip,
six-game collection, actual annotation, event-validation algorithm and streaming
full-video inference remain outstanding. No real accuracy improvement is claimed.

## Completed: expanded verification — 29 October 2026

[TEST_RESULTS.md](TEST_RESULTS.md) records the latest local testing: 57 unit tests,
31 recorded pipeline/environment runs and 8 benchmark integration checks all pass.
All 480 real review frames match independent decoding, and all three render modes
share the same analysis inputs. The original baseline still matches its 117-frame
reference. Single-frame input, incomplete detector batches, CPU fallback, fresh/cached
GPU runs, output decoding and corrupted-cache recovery passed.

Testing reproduced and fixed malformed-annotation save failures and a concurrent
load/save revision mismatch that could allow stale edits. New regression tests cover
both fixes. Sampled peak usage was 3.06 GiB process-tree RAM and 2,249 MiB total GPU
memory on the tested inputs. Model accuracy, physical speed calibration, validated
events and full-game memory use have not been established by these software checks.

## Completed: user-supplied portrait clip — 30 October 2026

Processed the full 253-frame, 8.44-second LeBron/Steph clip supplied by the user.
[INDEPENDENT_CLIP_RESULTS.md](INDEPENDENT_CLIP_RESULTS.md) links the enhanced/baseline
videos, 24 sample images, prediction labels, validation records and observed failures.
This is footage beyond the tutorial samples; training-data overlap is unknown.

Added `export_predictions.py` to stream readable annotated videos and sampled images
from existing analysis traces, with explicit prediction provenance. It leaves the
analysis algorithms unchanged. Fixed the output verifier to compare JSON timestamps
against the original source FPS when the encoded video rounds a fractional rate.
The full suite passes 61 tests, including four new export/timebase cases.

The new clip reveals team-assignment errors and fragmented tracks around player
overlap. Enhanced ownership coverage is 38.7%, not an accuracy result. Ground-truth
labels, validated events and full-game memory management remain outstanding.

## Completed: results consolidation and cleanup

At the user's request, final deliverables were consolidated into
[results](results/README.md). Retained one annotated video, three representative
images, the complete prediction trace/settings and compact verification records.
Removed duplicate renders, generated test inputs, old previews/logs and detection
caches. The original baseline reference now lives in `tests/fixtures/` so scratch
cleanup cannot remove it.

Net generated-file reduction is approximately 519.5 MiB; retained results occupy
16.1 MiB. Code, models, Python, input samples and the frozen benchmark remain intact.
All 61 tests passed after cleanup; retained output, source hashes and benchmark
fingerprints were checked. Detailed measurements are in `results/cleanup_report.json`.

## Completed: full highlights video with streaming processing

Processed the entire user-supplied Warriors/Timberwolves highlights source, covering
54,948 source frames and 916.7158 seconds. [Kept results](results/warriors_timberwolves/README.md)
include a full H.264/AAC annotated video, three images and an incremental JSON trace.
Analysis selects every fourth source frame, producing 13,737 frames at 14.985015 FPS
with identical running time. The sampled mode is separate from the frozen baseline.

Added one-frame-at-a-time processing and an incremental interface to the shared
possession estimator. All 733 saved earlier decisions still match exactly. The full
suite now passes 66 tests. Every final video frame, the audio, timing and trace were
validated. Sampled process RAM peaked at 2.25 GiB and reserved CUDA memory at 1,240 MiB.
An audio-packaging edge case was caught and fixed to preserve the final video frame.

Ownership coverage is 25.3%, not measured accuracy. Team errors, fragmented IDs,
missed camera cuts and replay duplication remain. Validated events and independent
annotation/evaluation remain outstanding. See [STREAMING_GUIDE.md](STREAMING_GUIDE.md).
# Completed: experimental full-rate tracking upgrade

Implemented `--tracking-mode robust` on `codex/tracking-reliability`, preserving
the saved baseline and existing commands. See [TRACKING_UPGRADE.md](TRACKING_UPGRADE.md)
for the architecture, controls and run instructions, and
[TRACKING_TEST_RESULTS.md](TRACKING_TEST_RESULTS.md) for measured results.

All 84 unit tests and the independent Windows CPU CI job pass. All 117 original
baseline ownership decisions and ball boxes match exactly. Full highlights
processing retained all 54,948 source frames at 59.94005994 FPS; independent decode
verified every output frame, original running time, AAC audio, provenance and
source integrity. Processing took 3,654 seconds, with 2.286 GiB sampled peak process
RAM and 1,524 MiB reserved CUDA memory. Batch size adapted to other applications'
RAM use without changing source frame rate or detector resolution.

Ball hypotheses now use multiple candidates, bounded motion prediction, graphics
exclusion and conservative head-region evidence. Player recovery uses same-shot
appearance/trajectory evidence and explicit uncertainty. Fragmented/overlapping
tracks remain in crowded footage; no general accuracy or identity-switch reduction
has been established. A five-frame assistant-reviewed failure regression is
documented separately and is not a held-out benchmark. The mode remains experimental.

No validated pass totals, physical movement metrics, replay recognition, court
calibration upgrade or analytics dashboard are introduced in this phase.
