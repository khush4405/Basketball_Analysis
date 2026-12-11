# Restore this working stage

Repository: https://github.com/khush4405/basketball-video-analysis

Named checkpoint: **`working-checkpoint-2026-10-30-v1`**

[Checkpoint release and complete asset downloads](https://github.com/khush4405/basketball-video-analysis/releases/tag/working-checkpoint-2026-10-30-v1)

This private checkpoint preserves the working project after successful full highlights
processing: 66 passing unit tests, the 15:16.7158 annotated video with audio, the
short-clip benchmark tools, incremental possession and bounded-image-memory analysis.
Predictions remain unvalidated against independent real possession/pass labels.

## Go back after a later experiment fails

Save any changes you want to keep by committing them or using Git stash first.
Then create a recovery branch from the checkpoint:

```powershell
git fetch origin --tags
git switch -c recovered-working-stage working-checkpoint-2026-10-30-v1
```

Use a different recovery branch name if that name already exists. This preserves
later commits on their original branches. Avoid force pushes and destructive resets.
To return to newer work, switch back to its branch, normally `main`.

Models and existing results stay on this PC when switching code branches. If those
files were changed or removed, restore them from the checkpoint release assets below.

## Complete asset backup

Git stores source, tests, configuration, pinned dependency lists, tutorial input
samples, the frozen pilot benchmark and the original baseline reference. Large
weights/media and the local Python runtime are attached to the release instead of
being placed in ordinary Git history. SHA256 checksums and archive contents are
recorded in [checkpoint/manifest.json](checkpoint/manifest.json).

Download these private release assets while signed in to the owning GitHub account:

| Archive | Contents | Extraction destination |
|---|---|---|
| `models-checkpoint.zip` | Three exact tutorial `.pt` models | Project folder |
| `results-checkpoint.zip` | Both final videos, images, predictions, validation and compact test records | Project folder |
| `python310-runtime.zip` | Project-local Python 3.10 runtime | Project folder |
| `fashionclip-cache.zip` | Exact cached FashionCLIP model, tokenizer and revision | Hugging Face hub cache |
| `user-input-clips.zip` | Both user-supplied original source videos | Project folder |

The first three archives include their directory names (`models/`, `results/`, and
`.python310/`), so extract them into the project folder rather than those subfolders.
The input archive extracts to `input_videos/user_provided/`. Recorded result metadata
still identifies the original Downloads paths; if those paths no longer exist,
use the restored source file and update the local result source path before rerunning
its verifier. File hashes can verify the bytes are identical.

For the FashionCLIP archive, use `$env:HF_HUB_CACHE` if configured; otherwise use
`$env:HF_HOME\hub`, or the default `$env:USERPROFILE\.cache\huggingface\hub`. The archive
contains only this model's cache folder, not Hugging Face login credentials.

The multi-gigabyte `.venv` installed package directory and disposable caches are not
archived. On a fresh checkout, extract the Python runtime, then run:

```powershell
.\setup.ps1
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`setup.ps1` recreates the environment from the pinned Windows requirements. The
model downloader skips restored weights that already exist. This runtime is for
Windows x64; the pinned CUDA build targets the current NVIDIA laptop setup.

## Continuing development safely

Make future changes on `main` or a new experiment branch. Commit and push working
changes regularly. The named checkpoint remains available separately even as `main`
advances. Generated videos, runtime folders and model weights remain ignored by Git;
make a new release asset snapshot if those resources change and need versioning.

The tutorial baseline is also retained as tag `tutorial-baseline` at upstream
commit `197eef8ad7dc0b4daeeaa2086275aeaca8fbb8eb`. The original framework is from
[Abdullah Tarek's basketball_analysis](https://github.com/abdullahtarek/basketball_analysis).
Its original history and attribution are preserved.
