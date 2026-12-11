$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    . (Join-Path $PSScriptRoot 'ensure_python.ps1')
    $projectPython = Initialize-ProjectPython
    & $projectPython -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }
    & $projectPython -m pip install -r requirements.windows.lock.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
    & $projectPython download_models.py
    if ($LASTEXITCODE -ne 0) { throw "Model download failed; see the original README's Drive links." }
} finally {
    Pop-Location
}
