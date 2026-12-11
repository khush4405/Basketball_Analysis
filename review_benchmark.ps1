param(
    [string]$Manifest = 'benchmarks/pilot/manifest.json',
    [int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
. (Join-Path $PSScriptRoot 'ensure_python.ps1')
$projectPython = Initialize-ProjectPython
& $projectPython -m benchmarking review --manifest $Manifest --port $Port --open
if ($LASTEXITCODE -ne 0) { throw 'Could not start the benchmark review screen. See the error above.' }
