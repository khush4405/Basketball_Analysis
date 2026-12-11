# Working together

GitHub is the shared source of truth. ChatGPT subscriptions do not share local
files, chats, environments or credentials. The private repository owner must add
the collaborator through GitHub's access settings before the friend can clone.

```powershell
git clone https://github.com/khush4405/basketball-video-analysis.git
cd basketball-video-analysis
.\setup.ps1
.\run_demo.ps1
git switch -c codex/your-feature
```

See `CHECKPOINT.md` for exact model/runtime/input assets and `TRACKING_UPGRADE.md`
for full-rate processing. Install GPU PyTorch through `setup.ps1`; use the local
`.venv\Scripts\python.exe`, not an unrelated global Python installation.

Before work, agree on module ownership in the table below or a GitHub issue. Make
small changes, run relevant tests, then push a feature branch and open a pull
request. Do not commit credentials, `.env`, model weights, environments, datasets,
generated videos or local result directories. Keep pinned requirements updated
only when a dependency is actually needed.

GitHub Actions runs the unit suite on Windows with CPU PyTorch for pushes and pull
requests. It does not download private checkpoint assets or run GPU integration
tests. Full detector/video checks still run locally on the laptop.

| Module | Current work allocation |
|---|---|
| Robust tracking, streaming, verification | This upgrade: `codex/tracking-reliability` |
| Court calibration and movement metrics | Unassigned; coordinate before starting |
| Dashboard and report UI | Unassigned; coordinate before starting |
| Reviewed benchmark annotations | Unassigned; record annotator and source split |

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
git add <specific-changed-files>
git commit -m "Describe the observable change"
git push -u origin codex/your-feature
```

Open the branch on GitHub and choose **Compare & pull request**. Include the
problem, resulting behaviour, tests and limitations. Review before merging; avoid
simultaneous edits to the same module. Preserve the working checkpoint tags and
use a new recovery branch rather than force-pushing or hard-resetting shared work.
