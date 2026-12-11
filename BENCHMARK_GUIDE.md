# Possession and pass benchmark

This milestone adds local annotation and evaluation to the tutorial framework.
It does not change model inference or the existing demo. The real pilot currently
contains **no possession or pass labels**, so no real accuracy result is available.

## Open the review screen

The screen runs locally at `http://127.0.0.1:8765/` while its server is running.
`review_benchmark.ps1` starts the project Python environment and opens this screen:

```powershell
.\review_benchmark.ps1
```

Testing and startup were handled directly on this computer. This command is kept
here for reproducibility, not as a task the user must perform now.

The screen decodes one original frame per request on CPU. It does not run the GPU
models or load entire videos into RAM. Tracking boxes can be shown for identity
mapping; model possession predictions are omitted from the review API and screen.
The frozen JSON trace files remain available on disk for experiments, so this is
not an access-controlled blinded study.

## Current pilot

| Clip | Source | Reviewed range | Duration | Status |
|---|---|---|---:|---|
| clip_01 | input_videos/video_1.mp4 | [0, 117) | 3.9 s | Unlabelled draft |
| clip_02 | input_videos/video_2.mp4 | [0, 120) | 4.0 s | Unlabelled draft |
| clip_03 | input_videos/video_3.mp4 | [0, 243) | 8.1 s | Unlabelled draft |

These are 480 frames at 30 FPS, all assigned to development. Clip 2 uses a prefix
of its 174-frame source. Clip 3 uses predictions obtained with white/red jersey
descriptions. Configuration summaries and all three methods' predictions are copied
under `benchmarks/pilot/traces/` and fingerprinted. Overwriting a demo output will
not change these copies. Source videos are referenced, not duplicated.

The game grouping is conservatively `tutorial_sources_unverified` for all three
clips. Original game identities and detector-training overlap have not been verified.
This pilot is **not** the planned 20-clip, six-game benchmark or an independent test
set. Verify source provenance before assigning distinct game groups. Keep every clip
from a verified game in one split. The loader rejects both game overlap and identical
source files appearing in different splits, even if their declared game names differ.

## Review procedure

1. Watch the original footage with tracking boxes hidden. Step with arrows, move
   ten frames with Shift + arrows, or play slowly. Frames are zero-based.
2. Create stable player IDs, for example `A1`, `A2`, and `B1`. Record their team and
   a useful visual description. These names are local to the clip, not jersey recognition.
3. Add possession intervals. Start is included; end is excluded. The last end is
   the frame count, not the last visible frame index. Record visibility separately.
4. Mark completed passes at the receiver's first controlled frame using stable
   player IDs. Mark “passes reviewed” only after reviewing the entire clip, including
   clips with no completed passes. A missing checkbox means event scores are unavailable.
5. Show tracking boxes and map track IDs to the visually annotated players. Split
   intervals when an ID switches person; join fragmented IDs through the same stable
   player identity using nonoverlapping intervals. Never assign identities just to
   make a prediction match the desired owner.
6. Save a draft during work. Mark reviewed only after labelling every frame and
   recording an annotator/provenance name. Use `unknown` for genuinely ambiguous
   footage; leave unreviewed intervals unlabelled rather than filling them with unknown.

| Annotation state | Owner | Meaning |
|---|---|---|
| controlled | Stable player ID | A player controls the ball, including a clearly attributable dribble. |
| unknown | null | Available footage does not support a reliable ownership judgement. |
| no_owner | null | Ball is loose or no player has control. |
| airborne | null | Ball is visibly in flight without an owner. |

Visibility is `visible`, `occluded`, or `uncertain`. The estimator currently cannot
classify flight reliably, so scoring merges `airborne` and `no_owner` into one class.
It keeps `unknown` separate. No-owner states must not be confused with unlabelled time.

Annotations are JSON files under `benchmarks/pilot/annotations/`. The server validates
boundaries, overlaps, identities, team consistency for passes, fingerprints and full
review coverage before saving. Writes replace files atomically and retain the previous
saved version in `.previous.json`. Concurrent stale saves are rejected rather than
silently overwriting another window. Removing a player requires removing its associated
labels/mappings before saving. Close the browser without saving to discard edits.

## Score the same inputs fairly

```powershell
.\.venv\Scripts\python.exe -m benchmarking evaluate --manifest benchmarks/pilot/manifest.json --output output_videos/pilot_benchmark_results.json
```

This writes JSON and a readable Markdown table. If any selected clip is still a
draft, normal evaluation reports `awaiting_annotations` and writes **no metrics**.
An empty test split reports `no_clips_in_split`. Neither case invents perfect zeros
or placeholder accuracy. Explicit `--allow-draft` supports partially labelled
development debugging only; it is rejected for the test split.

The report includes:

- Accuracy, macro F1, ownership prediction coverage, and accuracy/coverage restricted
  to controlled truth frames. Accuracy among assigned controlled frames is shown
  separately so abstention cannot masquerade as better total accuracy.
- Per-clip visible/occluded/uncertain subsets and enhanced confidence/coverage points.
  Confidence thresholds are development diagnostics, not calibrated probabilities.
- Unmapped predicted track counts. An unmapped assigned player remains an error,
  including on unknown truth frames; it is never silently dropped.
- Unsupported direct switches per minute of labelled footage: changes between
  adjacent assigned player identities with controlled truth, no labelled ownership
  boundary within 0.5 seconds, and no detected scene boundary. This is a defined
  instability proxy, not a complete measure of every false switch or missed cut.
- Pass precision, recall and F1 only for clips with an explicit complete event review.
  Matching requires the correct ordered stable player pair and a timestamp within
  ±0.5 seconds. Maximum-cardinality one-to-one matching prevents duplicate credit.
- Video, trace, manifest and annotation fingerprints so later changes are detectable.

Pass candidates reproduce the original tutorial counter, including its unlimited
unknown-gap carry. Their JSON records contain frame/time, sender and receiver track
IDs, mapped stable IDs, team and `confidence: null`. They are explicitly tagged
`tutorial_heuristic`; this milestone does not introduce the planned validated pass
detector. Track fragmentation can therefore produce a false pass even when mapped
possession is correct. Cross-team transfers are outside this pass-only scorer.

Macro F1 uses the union of truth and predicted classes, including incorrect unmapped
IDs. It is computed within each clip, then averaged across clips because `A1` in one
game is a different person from `A1` in another. Accuracy and event counts aggregate
over eligible frames/events. Undefined denominators are `null` in JSON and `N/A` in
the Markdown table. The JSON preserves each clip's label coverage and review status.

## Add genuine development/test data

Process each new source into an analysis trace first, then prepare a **new** folder:

```powershell
.\.venv\Scripts\python.exe -m benchmarking prepare --folder benchmarks/new_development --trace output_videos/new_clip.analysis.jsonl --game-id verified_game_01 --split development
```

Repeat `--trace` and `--game-id` for multiple clips; supply one verified game ID per
trace. Preparation never overwrites an existing benchmark folder. For a mixed split,
add `--test-game verified_game_03` for each held-out game to the same preparation
command. All clips belonging to those games become test clips; the others stay in
development. Unknown test game names and duplicate source files crossing splits are
rejected before writing. Keep the final test games untouched while tuning. The
target remains eight development clips from two games and twelve
test clips from four separate games, each approximately 10–20 seconds.

Timing currently assumes constant frame rate and a source-prefix trace beginning
at frame zero. Trim/re-encode source clips before inference when a different range
is needed. Variable-frame-rate timestamps and arbitrary source offsets are not supported.

## Verification and next work

All 51 unit checks passed locally, including earlier pipeline checks and 16 new
benchmark/server cases. Browser checks exercised real clip selection, stepping and
tracking overlays; a separate **fictional** clip exercised player entry, intervals,
mapping, pass entry, draft save, complete review and persistence after reload.
Its labels and perfect synthetic scores are solely software fixtures, stored under
`output_videos/benchmark_ui_smoke_20261025/`, never in the real pilot.

Cleanup note: those generated fictional fixtures and scratch videos were later
pruned at the user's request. Compact verification records remain under `results/`.
The real frozen pilot remains under `benchmarks/pilot/`; test runners regenerate
their temporary fixtures when needed.

The next algorithm milestone is evidence-validated pass detection. Real independent
labels are required before tuning or claiming possession/pass accuracy improvements.
Bounded-memory full-video inference also remains separate work; the existing demo
still loads its selected frames and should retain its short default limit.
