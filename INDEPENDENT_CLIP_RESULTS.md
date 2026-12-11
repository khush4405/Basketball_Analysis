# User-supplied clip — kept results

The full user-supplied LeBron/Steph clip was processed: **253 frames, 8.44 seconds**,
608 × 1080 input, approximately 29.97003 FPS. It is additional footage beyond the
three tutorial samples; detector training-data overlap remains unknown.

## Retained outputs

- [Final annotated video](results/lebron_steph/annotated.mp4)
- [Starting frame](results/lebron_steph/frames/frame_00000.jpg)
- [Possession example](results/lebron_steph/frames/frame_00060.jpg)
- [Crowded play example](results/lebron_steph/frames/frame_00180.jpg)
- [Full predictions for all three methods](results/lebron_steph/clip.analysis.jsonl)
- [Comparison summary and settings](results/lebron_steph/clip.summary.json)
- [Labels for the three kept images](results/lebron_steph/frame_labels.json)
- [Validation record](results/lebron_steph/validation.json)

Duplicate renders, the separate baseline video, extra images and intermediate test
files were pruned at the user's request. Baseline/temporal/enhanced predictions
remain in the full trace and can be rendered again from the original source.

The source file remains at the supplied Downloads location. The retained video is
silent and adds a readable panel below the original image (608 × 1248 output).
Labels are automatic model predictions, not reviewed ground truth or recognized
player identities. Inference used existing models and unchanged possession settings,
with `white shirt` and `black shirt` team prompts.

## Diagnostics and limits

| Method | Frames with an assigned owner | Prediction coverage |
|---|---:|---:|
| Tutorial baseline | 103 / 253 | 40.7% |
| Temporal carry only | 144 / 253 | 56.9% |
| Enhanced | 98 / 253 | 38.7% |

There were 211 raw ball detections and 136 surviving the existing motion filter.
Coverage is not accuracy. Some dark jerseys were assigned to the white team, and
tracking fragmented during overlap near the basket (25 track IDs). No thresholds
were tuned on the clip and no predictions were manually corrected. Pass, court
mapping, speed and shot measurements remain unvalidated.

Both original delivery videos and all 24 initially exported images were checked
before pruning. Only the enhanced video and three images are retained. Their
prediction index was updated to match the retained files. Sampled process-tree RAM
peaked at 2.56 GiB; total device GPU memory peaked at 2,073 MiB.

The initial checker falsely rejected fractional-FPS timestamps because MP4V rounds
the output rate to 29.97. The checker now uses the original source timebase; a
regression test passes. This did not change inference predictions. The complete
suite passed 61 tests. Compact test records are in [results](results/README.md).

## Regenerate a baseline display when needed

```powershell
.\.venv\Scripts\python.exe export_predictions.py --analysis results/lebron_steph/clip.analysis.jsonl --output-folder output_videos/lebron_steph_baseline --method baseline --team-1 "white jerseys" --team-2 "black/red jerseys"
```
