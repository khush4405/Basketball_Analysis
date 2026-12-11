# Sampled tracking and player-first possession

Robust tracking now processes and saves approximately 15 FPS by default while
keeping the 1280-pixel detectors and existing ball-selection logic. The original
tutorial, legacy runner and saved GitHub checkpoint remain unchanged. No training
or new dependencies were introduced.

## Run

```powershell
.\run_robust.ps1 -Video "C:\path\game.mp4" -Output "results\new_run" -Team1 "white shirt" -Team2 "blue shirt"
```

Use a new output folder each time. `-PossessionMode current` is the default and
selects the previous possession logic. `-PossessionMode revised` explicitly tests
the experimental revision; its quality gate failed, so it was not promoted.
`-FullRate` restores every-source-frame processing. Direct Python
options are `--sample-fps 15`, `--possession-mode current|revised`, and `--full-rate`;
the two rate options are mutually exclusive. Inputs are assumed constant frame
rate, as before. No speed or accuracy promise applies to other videos.

## Behaviour

An observed player can own the ball with an unknown team. Team percentages exclude
unknown-team control and disclose their confirmed-known-team denominator. A
confident referee detection overlapping a player track by more than 0.7 IoU
excludes that track from revised possession; predicted-only players are excluded.

Ownership requires 0.2 seconds and at least two actual ball observations. Missing
or weak evidence can carry an existing observed owner for less than 0.3 seconds.
Ambiguous overlap can retain a plausible established owner for less than 0.13
seconds, bounded also by the missing-evidence timeout. Neither type of carry
counts as confirmed control, and neither refreshes the last confirmation time.
Clear conflicting evidence, release, scene exclusion, cuts and missing observed
owners stop continuity. Scores are heuristic, not probabilities.

The close-up/insufficient-player screen is retained, with explicit exclusion
reasons. Replays are not recognised or deduplicated. Video-time control is not
official game possession. Ball/head errors and player fragmentation remain
possible and can still make possession wrong.

## Outputs and compatibility

New robust traces use schema 4. Original source indices/timestamps and detection
provenance remain explicit. `methods.current` and `methods.revised` share the
same tracking evidence; `methods.enhanced` aliases the selected display method.
Each possession record has owner, team ID (-1 means unknown), state, confidence
and decision reason. Existing schema 2/3 outputs remain verifiable.

`possession_timeline.csv` contains contiguous state/owner/team/reason intervals.
Durations run from each sampled timestamp to the next, with the final interval
clipped to the selected source end. `team_summary.json` separates confirmed,
uncertain, unknown and unassigned seconds and discloses unknown-team time.
The original full trace is retained for frame-level heuristic confidence.

## Reproduce the comparison

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe verify_possession_revision.py cached --output results/review_cached_new
.\.venv\Scripts\python.exe verify_possession_revision.py fresh --output results/review_fresh_new
.\.venv\Scripts\python.exe evaluate_possession_revision.py --cached results/review_cached_new --fresh results/review_fresh_new --output results/review_new.json
```

The frozen manifest selects eight development and four regression excerpts from
the same previously inspected highlights video, each 600 source frames (10.01
seconds). It is not an independent research test set. Sparse review labels are
assistant-reviewed source images with approximate ball centres and player torso
anchors. Ambiguity is recorded explicitly. They are not auto-generated labels
or dense ground truth; sparse samples alone cannot establish switch rates.
An additional 213 consecutive sample frames in ten short windows were reviewed
to audit control stability and manually map track IDs to the controlling person.
This covers only 14.214 seconds, not every interval of the twelve clips.

The unchanged previous method reproduced all 54,948 archived frame decisions
exactly. Fresh 15 FPS runs are a separate sampling experiment: decimating a saved
60 FPS trace does not reproduce 15 FPS tracker history or clip initialisation.
Accuracy release decisions must use reviewed errors, not assignment coverage.

## Quality gate: not passed

All twelve fresh 15 FPS excerpts passed structural/audio verification. Sparse
review improved correct ownership, and approximate ball-centre recall did not
drop. However, in the consecutive-frame regression subset the revised method
introduced one false ownership switch across an unknown gap (previous: zero),
and correct owner frames fell from 20/72 to 19/72. The samples are too small for
a general accuracy claim, but the failure is sufficient to reject promotion.
Both methods had zero direct adjacent-frame switches in those windows; reporting
only that count would hide the gap-spanning failure.

No full-video rerun was started, following the agreed quality gate. The revised
logic and its comparison clips remain available for diagnosis. Specific failures
include a false ball candidate establishing the wrong player and broad overlapping
player boxes favouring the defender over the actual dribbler. More permissive
team eligibility helps some true owners but also exposes these errors.

See [POSSESSION_REVISION_RESULTS.md](POSSESSION_REVISION_RESULTS.md) for measured
results and the local comparison-video locations.

## Training decision

No evidence yet establishes that retraining is required. Correct detector
candidates can still be selected incorrectly (the reviewed 14:46.686 head
example), and correct ball/player detections can still receive a wrong owner.
First separate detection misses, association errors and ownership errors.
Detector fine-tuning addresses repeated candidate misses; a learned possession
model would require a larger, appropriately split labelled sequence dataset.
