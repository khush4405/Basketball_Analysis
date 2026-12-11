# Local verification results

## Full highlights streaming verification

The latest suite passes **66 unit tests**. The full user-supplied Warriors/Timberwolves
highlights video was processed with bounded image memory and independently checked:
13,737 output frames, the full 916.7158-second source duration, all trace records,
three sample images, unchanged source hash and decodable audio. The source has 54,948
frames; inference/output samples every fourth frame at 14.985015 FPS.

All 733 previous saved possession decisions across four clips still match the
incremental implementation. A 30-second GPU smoke test passed before full processing.
An audio-packaging regression that removed a final video frame was reproduced,
fixed and retested; the final file retains every frame. Process RAM stayed near
2.25 GiB rather than growing with video pixels. Peak reserved CUDA memory was
1,240 MiB, a per-process allocator figure distinct from the older total-device
measurements below.

See [the result and validation links](results/warriors_timberwolves/README.md).
This verifies processing and data integrity, not basketball accuracy. The earlier
counts below are historical records, not newly rerun full verification workloads.

Testing was executed directly on this PC. Large generated videos, duplicate images
and scratch logs were subsequently pruned at the user's request. The useful final
clip and compact records are kept under [results](results/README.md).

## Completed checks

- **61 unit tests pass**, covering possession timing, missing evidence, ambiguity,
  caches, detector confidence, frame reporting, video I/O, annotation/scoring and
  readable video/image export.
- The 29 October run recorded **31 passing pipeline/environment runs**, including
  the initial unit suite and its rerun after fixes. It exercised all three tutorial
  clips in all three analysis modes, fresh/cached GPU inference, CPU fallback,
  the PowerShell launcher, 25/60 FPS, blank footage, a 900-frame input limited to
  120 frames, full 243-frame input, single-frame input and an incomplete final batch.
- **8 benchmark integration checks passed**: all 480 pilot review frames matched
  independent decoding, 27 concurrent frame requests passed, and pass matching
  agreed with exhaustive search on 100 generated cases. Evaluation withheld
  unreviewed real accuracy metrics. Real benchmark files stayed unchanged.
- The additional user-supplied 253-frame portrait clip was processed and verified.
  See [its report](INDEPENDENT_CLIP_RESULTS.md).
- The three render modes shared their analysis inputs. Original baseline ownership
  and processed ball boxes matched the 117-frame reference. That reference is now
  preserved in `tests/fixtures/tutorial_baseline_reference.json`, outside scratch space.

## Problems reproduced and fixed

1. Missing court detections could crash projection; alignment is now preserved.
2. Invalid/truncated caches stopped processing and failed writes could damage a
   prior cache; invalid caches now trigger recomputation and writes are atomic.
3. Malformed annotation/save objects could drop a connection; input shapes and
   timestamps now validate and invalid saves preserve existing labels.
4. Concurrent loading/saving could pair old labels with a new revision; labels and
   revision are now read under the same save lock.
5. Report timestamps were checked against the rounded output FPS; the verifier
   now checks them against the exact source rate.

Regression tests cover these fixes. Historical failure logs and large generated
fixtures were removed during cleanup; compact pass records remain.

## Resource observations

| Workload | Sampled process-tree RAM peak | Sampled total GPU memory peak |
|---|---:|---:|
| 29 October verification workloads | 3.06 GiB | 2,249 MiB |
| User-supplied portrait clip | 2.56 GiB | 2,073 MiB |

GPU readings include other applications. Peaks are sampled, not guaranteed maxima.
Full-game memory use and real-time processing are unproven. The inference pipeline
still loads selected frames into RAM; cleanup of disk files does not change that.

## Retained evidence

- [Latest unit-test log](results/verification/latest_unit_tests.log)
- [Pipeline check records](results/verification/pipeline_checks.json)
- [Benchmark check records](results/verification/benchmark_checks.json)
- [Final additional clip](results/lebron_steph/annotated.mp4)
- [Clip validation](results/lebron_steph/validation.json)
- [Cleanup record](results/cleanup_report.json)

Historical log/command paths inside the JSON identify completed runs; those temporary
files were intentionally pruned. Models, source code, tests, Python, small tutorial
inputs and the frozen pilot benchmark remain available. Test runners create fresh
scratch outputs when rerun.

Use the project Python with `-m unittest discover -s tests -v`, `verify_project.py`,
or `verify_benchmark.py`. A full verification rerun regenerates its test videos;
it is not needed merely to continue normal project work.

**Accuracy remains unestablished.** Real labels are still drafts. Synthetic fixtures
verify scoring software only. Team assignment, court/speed mapping and pass counters
have known limitations; passing software tests is not a basketball accuracy result.
