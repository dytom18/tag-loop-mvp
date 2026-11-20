$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv-milvus\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    & (Join-Path $root ".venv\Scripts\python.exe") -m venv (Join-Path $root ".venv-milvus")
}

& $python -m pip install -r (Join-Path $PSScriptRoot "requirements\requirements-milvus.txt")
Write-Host "Milvus client environment ready: $python"
