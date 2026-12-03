$ErrorActionPreference = "Stop"
$demoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $demoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Virtual environment not found. Follow README.md to install dependencies."
}

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
Push-Location $demoRoot
try {
    & $python -m src.app --port 4174
} finally {
    Pop-Location
}

