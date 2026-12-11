function Initialize-ProjectPython {
    $environmentFolder = Join-Path $PSScriptRoot '.venv'
    $environmentPython = Join-Path $environmentFolder 'Scripts\python.exe'
    $localRuntimeFolder = Join-Path $PSScriptRoot '.python310'
    $localPython = Join-Path $localRuntimeFolder 'python.exe'
    $preferredHome = '-'
    if (Test-Path -LiteralPath $localPython) { $preferredHome = $localRuntimeFolder }

    # An existing launcher can still point to a missing or moved base installation.
    $healthy = $false
    if (Test-Path -LiteralPath $environmentPython) {
        try {
            & $environmentPython -c "import sys; assert sys.version_info[:2] == (3, 10); assert sys.argv[1] == '-' or sys.base_prefix.casefold() == sys.argv[1].casefold()" $preferredHome *> $null
            $healthy = $LASTEXITCODE -eq 0
        } catch { $healthy = $false }
    }
    if ($healthy) { return $environmentPython }

    $basePython = $null
    if (Test-Path -LiteralPath $localPython) {
        $basePython = $localPython
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            $candidate = & py -3.10 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0) { $basePython = $candidate }
        } catch { $basePython = $null }
    }
    if (-not $basePython) {
        throw 'Python 3.10 is unavailable. Restore the project .python310 folder, or install Python 3.10 and run setup.ps1.'
    }

    Write-Host 'Repairing the project Python environment (keeping installed packages)...'
    & $basePython -m venv $environmentFolder | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the project Python environment.' }
    return $environmentPython
}
