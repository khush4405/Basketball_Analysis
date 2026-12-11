# Tracking upgrade verification

Status: **experimental**. Software verification is separate from model accuracy.

## Completed short tests

- 84 unit tests passed, including the original 66 tests.
- All 117 saved tutorial baseline possession decisions and ball boxes match exactly.
- Six end-to-end matrix runs decoded and verified every video frame, timestamp and
  audio stream. They cover 4/8/16 CPU threads, FP16/FP32 and 640/960/1280 inputs.
- A 600-frame, 59.94006 FPS highlights smoke test verified all frames and audio.
- The complete 253-frame portrait result was independently decoded and verified.
- Background decoding and encoding preserve frame order/count; cancellation and
  decoder failure are tested. Prediction expiry, conflicting evidence, cuts,
  exposure changes, graphics exclusion, ambiguous identities and duplicate identity
  prevention have regression coverage.

## Measured complete-pipeline performance

Measurements include decode, tracking, team/appearance processing, rendering and
audio packaging, but exclude initial model loading. The short sample is 117 frames
and is too small to establish sustained full-game throughput.

| Configuration | Analysed frames/sec |
|---|---:|
| 1280 / FP16 / 4 CPU threads | 13.28 |
| 1280 / FP16 / 8 CPU threads | 13.37 |
| 1280 / FP16 / 16 CPU threads | 13.23 |
| 1280 / FP32 / 8 CPU threads | 8.46 |
| 960 / FP16 / 8 CPU threads | 16.98 |
| 640 / FP16 / 8 CPU threads | 25.65 |

Eight threads were the fastest measured option, with a small margin. FP16 and FP32
agreed on all 117 ball-state and possession-ID decisions in the final matrix;
mean ball-box IoU on the 66 jointly observed frames was 0.9645. This establishes
numerical consistency on this clip, not accuracy. The full-rate run uses 1280, FP16,
batch 4 and 8 threads. Larger batches had already proved slower in detector-only
profiling; spare VRAM is not a reason to allocate unhelpful larger batches.

## Targeted ball regression

Five deliberately selected portrait frames were visually reviewed by the assistant
using source crops. Coarse center matches use a 22-pixel tolerance. This is not
independent human annotation or a representative test sample.

| Shared-candidate rule | Correct observations | Incorrect observations | Head errors | Missed ball frames |
|---|---:|---:|---:|---:|
| Legacy selection/displacement | 1 | 1 | 1 | 4 |
| Robust tracking | 3 | 0 | 0 | 2 |

On these five examples only, observed-selection precision/recall were 0.50/0.20
for the legacy rule and 1.00/0.60 for robust tracking. These figures must not be
quoted as the system's overall accuracy. Player-identity accuracy remains
unmeasured. The left side of the exported comparison shows the legacy ball rule
on shared candidates, not a separate full legacy player-tracking experiment.

## Full-video check

The full original-rate highlights run is recorded under
`results/tracking_upgrade/highlights_full/`. It processed all **54,948 source frames**
at 59.94005994 FPS, covering 916.7158 seconds (15:16.7158). Detector input remained
1280 with FP16 and 8 CPU threads. Starting batch 4 fell to 2 and then 1 at source
frames 32,792/32,794 because available system RAM fell below the configured reserve.
No source frames or detector resolution were discarded.

| Measurement | Full run |
|---|---:|
| Processing and packaging time, excluding model load | 3,654.141 seconds |
| Total wall time including model load/source hash | 3,657.875 seconds |
| Complete-pipeline throughput | 15.04 source frames/sec |
| Sampled peak process RAM | 2.286 GiB |
| Peak PyTorch reserved GPU memory | 1,524 MiB |
| Maximum periodically sampled total GPU memory | 2,868 MiB |
| Periodically sampled GPU utilisation, median / maximum | 72% / 90% |
| Maximum sampled GPU temperature | 66 C |
| First / last decile median process RSS | 1.586 / 1.260 GiB |

The memory samples show no net growth; they are not a continuous process-tree or
system-commit measurement. Source-code hashes match those captured at run start.
Detector latency samples (excluding ROI/CLIP) had a 63 ms median and 79 ms 95th
percentile per frame; these samples are bounded to recent batches.

There were 28,452 observed, 16,698 predicted and 9,798 lost ball frames. These are
coverage categories, not correct/incorrect labels. The run created 1,851 persistent
same-shot IDs and detected 78 scene starts. These are not unique athletes or an
identity-switch measurement. Crowded-frame review still shows fragmentation and
overlapping estimates. No broad tracking accuracy improvement is claimed.

The earlier 640-input, approximately 15 FPS sampled run processed 13,737 frames at
19.86 analysed frames/sec, using about 2.25 GiB process RAM and 1,240 MiB reserved
GPU memory. The new run analyses four times as many source frames at higher detector
resolution, so these timings must not be interpreted as a tracking-only comparison.

**Final verification: PASS.** The independent verifier decoded all 54,948 output
frames at 59.94005994 FPS and the AAC audio. Running time is exactly 916.7158 seconds;
source SHA256 is unchanged. All three representative images, 78 scene boundaries,
timestamps, player boxes, identity uniqueness, prediction expiry and possession
evidence passed their checks. The detailed record is `validation.json`.

The Windows CPU GitHub Actions job also passed independently:
https://github.com/khush4405/basketball-video-analysis/actions/runs/41072505292

## Remaining release gates

No independently reviewed, representative dense detection/identity benchmark exists.
Broad ball recall, head false-positive rates, player ID switches and incorrect
identity merges cannot yet be claimed to improve. Scene filtering is not replay
recognition, and no passes, physical speeds, distances or match totals are reported.
The original baseline remains available and the new mode remains opt-in.
