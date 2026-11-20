$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Virtual environment not found. Create .venv and install ops/requirements/requirements.txt first."
}

$env:PPNLP_HOME = Join-Path $root ".paddlenlp_home"
$env:HF_HOME = $env:PPNLP_HOME
$paddleCache = Join-Path $env:USERPROFILE ".cache\paddle\dataset"
New-Item -ItemType Directory -Force -Path $paddleCache | Out-Null

& $python -m pip install --no-deps "paddlenlp==2.8.1"
& $python -m pip install -r (Join-Path $PSScriptRoot "requirements\requirements-uie.txt")
Push-Location $root
try {
    & $python -m tools.download_uie_model
    if ($LASTEXITCODE -ne 0) {
        throw "UIE model download failed."
    }

    & $python -m unittest discover -s tests -p "test_uie_real_model.py" -v
    if ($LASTEXITCODE -ne 0) {
        throw "UIE real-model smoke test failed."
    }
} finally {
    Pop-Location
}

Write-Host "UIE setup and real-model smoke test complete."
