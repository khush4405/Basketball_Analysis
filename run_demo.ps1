param(
    [string]$Video = "input_videos/video_1.mp4",
    [int]$MaxFrames = 120,
    [string]$Team1 = "white shirt",
    [string]$Team2 = "dark blue shirt",
    [ValidateSet('baseline', 'temporal', 'enhanced')]
    [string]$Method = 'baseline'
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    . (Join-Path $PSScriptRoot 'ensure_python.ps1')
    $projectPython = Initialize-ProjectPython
    & $projectPython main.py $Video --max_frames $MaxFrames --batch_size 1 --team_1 $Team1 --team_2 $Team2 --method $Method --output_video "output_videos/${Method}_demo.mp4"
    if ($LASTEXITCODE -ne 0) { throw "The demo failed. See the error above." }
} finally {
    Pop-Location
}
