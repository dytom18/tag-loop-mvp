$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv-ml\Scripts\python.exe"
$runtimePath = Join-Path $root "data\bge.runtime.json"
$logDir = Join-Path $root "logs"

if (-not (Test-Path -LiteralPath $python)) {
    throw "BGE environment not found. Run .\ops\setup_bge.ps1 from the project root."
}

try {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:4182/health" -TimeoutSec 3
    if ($health.running) {
        Write-Host "BGE service is already running."
        exit 0
    }
} catch {
    $health = $null
}

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$process = Start-Process `
    -FilePath $python `
    -ArgumentList @("-m", "src.services.bge_service", "--port", "4182") `
    -WorkingDirectory $root `
    -RedirectStandardOutput (Join-Path $logDir "bge.out.log") `
    -RedirectStandardError (Join-Path $logDir "bge.err.log") `
    -WindowStyle Hidden `
    -PassThru
@{
    pid = $process.Id
    started_at = (Get-Date).ToString("o")
    url = "http://127.0.0.1:4182"
} | ConvertTo-Json | Set-Content -LiteralPath $runtimePath -Encoding UTF8

$ready = $false
for ($i = 0; $i -lt 240; $i++) {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:4182/health" -TimeoutSec 3
        if ($health.running) {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 1
    }
}
if (-not $ready) {
    Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    throw "BGE service failed. Check logs/bge.err.log"
}
Write-Host "BGE service is ready: http://127.0.0.1:4182"
