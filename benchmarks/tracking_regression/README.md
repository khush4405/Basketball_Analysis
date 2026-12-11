# Tracking regression examples

These sources were already inspected during development. They are **not held-out
research test data**, and their overlap with detector training footage is unknown.
No retraining is part of this upgrade.

| Source | Role | Cases |
|---|---|---|
| Tutorial video 1, all 117 frames | Development and numerical/performance matrix | Dribbling, camera movement, player overlap, missing detections |
| Supplied portrait LeBron/Steph clip, all 253 frames | Targeted failure regression | Head confusion, overlays, camera movement, crowded players |
| Supplied Warriors/Timberwolves highlights, all 54,948 frames | Streaming integration and resource test | Broadcast transitions, intro graphics, gameplay, close-ups and long duration |

`portrait_ball_review.json` records five source-frame ball centers and head regions
visually reviewed by the assistant. The sixth inspected frame was excluded because
the ball center was uncertain. These examples were deliberately selected around a
known failure and must not support claims of broad accuracy or generalisation.
Coordinates use the original portrait source dimensions; source SHA256 prevents
accidental scoring against another clip.

Run `evaluate_tracking_regression.py` on a complete robust portrait result. Both
rules receive the same candidate stream. The legacy side reproduces the maximum-
confidence selection and displacement rule, including its limitations; it is not
an exact reproduction of original inference at a different resolution. Only
observed selections enter the precision/recall calculation. Predictions stay
separate and do not improve these scores.

There are no independently reviewed dense player boxes or stable identities here.
Player precision/recall, identity-switch rates, incorrect identity merges and
occlusion accuracy therefore remain unmeasured. Extend the existing annotation
workflow with independently reviewed labels before making those claims. Split new
training, development and test data by game/source, never randomly by frame.
