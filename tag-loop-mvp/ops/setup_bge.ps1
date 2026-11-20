$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv-ml\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    & (Join-Path $root ".venv\Scripts\python.exe") -m venv (Join-Path $root ".venv-ml")
}

& $python -m pip install --upgrade pip
& $python -m pip install torch torchvision torchaudio `
    --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r (Join-Path $PSScriptRoot "requirements\requirements-bge.txt")

Write-Host "BGE/SetFit environment ready: $python"
