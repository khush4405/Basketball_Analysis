# Frozen possession pilot

`manifest.json` selects twelve 600-frame source excerpts before tuning: eight
development, four regression. At 59.940 source FPS each spans 10.01 seconds.
Selections include a lineup graphic and close-ups to check scene exclusion as
well as dribbles, passes, overlap, occlusion and cuts.

`review.json` contains assistant visual annotations of 120 systematically spaced
source frames plus one previously inspected ball/head failure. Positions use
original 1280x720 source coordinates. Player torso anchors allow spatial mapping
independent of run-specific tracker IDs. Uncertain ball visibility is excluded
from ball metrics and counted explicitly. Unknown ownership is not evidence of
an airborne or loose ball.

`dense_review.json` contains 213 consecutive 14.985 Hz samples in ten short
windows, with manually checked controlling-player mappings for cached60 and
fresh15 traces. Initial crop-based mapping proposals were visually reviewed and
corrected; proposals are not ground truth. Same-person tracker fragments map to
the same physical owner. Both adjacent and gap-spanning false switches are scored.

These are small development/regression checks on previously inspected footage,
not independent research evaluation. The complete twelve clips do not yet have
dense possession annotations. No pass-event accuracy, whole-video ownership
accuracy, official game statistics or universal model-quality claim is supported.

See `POSSESSION_REVISION_RESULTS.md` at the repository root for the failed quality
gate and `verify_possession_revision.py` / `evaluate_possession_revision.py` to
reproduce. Use new output folders to preserve existing evidence.
