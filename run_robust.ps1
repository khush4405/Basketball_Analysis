param(
    [Parameter(Mandatory=$true)][string]$Video,
    [string]$Output = 'results/robust_latest',
    [string]$Team1 = 'white shirt',
    [string]$Team2 = 'blue shirt',
    [double]$SampleFps = 15,
    [switch]$FullRate,
    [ValidateSet('current','revised')][string]$PossessionMode = 'current'
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $rateArguments = if ($FullRate) { @('--full-rate') } else { @('--sample-fps', $SampleFps) }
    & "$PSScriptRoot\.venv\Scripts\python.exe" stream_video.py $Video --output-folder $Output --tracking-mode robust --team-1 $Team1 --team-2 $Team2 --possession-mode $PossessionMode @rateArguments
    if ($LASTEXITCODE -ne 0) { throw 'Tracking failed. Partial results were retained for diagnosis.' }
    & "$PSScriptRoot\.venv\Scripts\python.exe" verify_stream_output.py $Output
    if ($LASTEXITCODE -ne 0) { throw 'Output verification failed.' }
} finally { Pop-Location }
