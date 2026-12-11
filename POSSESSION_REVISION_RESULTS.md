# 15 FPS possession revision: verification and failed promotion gate

## Result

Robust processing/export now defaults to about 15 FPS with the existing 1280-pixel
detectors. The previous possession method remains the default. The new method is
available with `--possession-mode revised`, but is experimental and was not
promoted: one consecutive-frame regression window introduced an extra wrong-owner
switch across an unknown gap. The agreed gate prevented a full-highlights rerun.
No retraining, dependencies, model weights or tutorial-baseline changes were made.

## Verification

- 104 unit tests passed, preserving the original 84 and adding 20 checks.
- Previous robust possession reproduced all 54,948 archived decisions exactly,
  including owner, state, confidence and reason (zero mismatches).
- Twelve frozen excerpts: eight development, four regression; 600 source frames
  each, 10.01 seconds. Fresh runs decoded/exported 1,800 analysis frames at
  14.985014985 FPS, with source timestamps, audio and duration verified.
- Explicit full-rate/current-mode smoke: 117 frames at 30 FPS, independently
  verified after the sampling change.
- Summed excerpt processing time: 186.405 seconds, excluding repeated model loads.
  Sampled process RAM peak: 2.404 GiB; peak reserved CUDA: 1,524 MiB. This is a
  short-excerpt measurement, not a sustained full-video benchmark.
- The combined review video decoded 1,800 frames (120.12 seconds); comparison
  video decoded 450 frames (30.03 seconds). Both retain decodable AAC audio.

## Source-reviewed pilot

The source SHA256 is
`d24818b3cbddeb51bd973ba51140baff5f3711b71a5785c5c2be0567911931fa`.
The manifest was frozen before tuning. Review comprises 120 regularly spaced
source frames plus the previously known head-selection failure, and 213 consecutive
15 Hz frames in ten short dribble/overlap windows (14.214 seconds). All reviews
were performed by the assistant; this is not independent human ground truth or a
held-out research test. The full twelve clips do not yet have dense interval
annotations. Unknown labels and uncertain visibility are explicit.

Comparison within each row uses identical detections/tracks/team evidence. The
60 FPS and fresh 15 FPS variants have different temporal histories and are
separate pipeline experiments. Track IDs are mapped spatially for sparse points
and manually to the controlling person in consecutive windows. Unmapped sparse
owner anchors count as errors in conservative accuracy.

| Fresh 15 FPS review | Previous possession | Revised possession |
|---|---:|---:|
| Sparse development: correct owners / 38 controlled samples | 4 | 10 |
| Sparse regression: correct owners / 26 controlled samples | 8 | 8 |
| Consecutive development: correct owners / 137 controlled samples | 20 | 62 |
| Consecutive regression: correct owners / 72 controlled samples | 20 | 19 |
| Consecutive regression: false switches including unknown gaps | 0 | 1 |

Both had zero adjacent-frame direct switches in these windows. Reporting only
that metric would conceal the gap-spanning failure. Rates over five seconds of
regression windows are unstable; the event counts above are more interpretable.

Approximate ball-centre review used a 22-pixel tolerance. Of 66 labelled visible
balls, cached 60 FPS selected 23 correct centres and fresh 15 FPS selected 26.
Conditional precision was 54.8% versus 63.4%; recall 34.8% versus 39.4%. Forty-five
uncertain-visibility frames were excluded and ten lineup-graphic frames were
verified ball-absent. These are coarse pilot measurements, not detection AP or
evidence that 15 FPS generally improves ball tracking. The five-point recall-loss
gate passed here; the ownership/switch gates did not.

## Failure examples

- Source frame 32184 (536.9364 seconds): the real dribbler is Player 11. The
  previous method selected that player; the revision selected Player 7, whose
  broad overlapping box covers the same ball area. Removing the known-team gate
  exposes this geometric ambiguity.
- Source frame 32092: a false observed ball near a different player can establish
  the wrong owner. More permissive team eligibility does not repair ball selection.
- Source frame 53148 (886.6858 seconds): the archived full-rate tracker selected
  a player's head despite a higher-confidence true-ball candidate above the hoop.
  The case remains in the frozen pilot; it is not presented as fixed.

These support further work on candidate association and overlapping-player
ownership. Detector training should be considered only after failure labels show
repeated missing true-ball candidates; possession-model training needs a larger
labelled sequence dataset with game-separated evaluation.

## Local deliverables

`results/possession_revision/deliverables/` contains `review_reel.mp4`,
`comparison.mp4`, three matching comparison images, `possession_timeline.csv`,
`team_summary.json` and media validation. These describe selected excerpts and
experimental predictions, not full-game totals. Individual runs retain both
possession methods and their complete evidence. `evaluation.json` in the parent
folder contains the exact review scores, annotations' hashes and failed gate.

See [POSSESSION_REVISION.md](POSSESSION_REVISION.md) for commands, schema 4,
uncertainty handling and reproduction. The previous results and GitHub checkpoint
are preserved.
