$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv-milvus\Scripts\python.exe"
$runtimePath = Join-Path $root "data\milvus_service.runtime.json"
$logDir = Join-Path $root "logs"
$milvusDb = "./data/milvus_lite/tagloop.db"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Milvus client environment not found. Run .\ops\setup_milvus.ps1 from the project root."
}
New-Item -ItemType Directory -Force -Path (Join-Path $root "data\milvus_lite") | Out-Null
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

try {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:4181/health" -TimeoutSec 2
    if ($health.status -eq "ok") {
        Write-Host "Milvus Lite service is already running."
        exit 0
    }
} catch {
    $health = $null
}

Remove-Item Env:MILVUS_URI -ErrorAction SilentlyContinue
$process = Start-Process `
    -FilePath $python `
    -ArgumentList @(
        "-m", "src.services.milvus_service",
        "--port", "4181",
        "--uri", $milvusDb,
        "--dimension", "768"
    ) `
    -WorkingDirectory $root `
    -RedirectStandardOutput (Join-Path $logDir "milvus-service.out.log") `
    -RedirectStandardError (Join-Path $logDir "milvus-service.err.log") `
    -WindowStyle Hidden `
    -PassThru
@{
    pid = $process.Id
    started_at = (Get-Date).ToString("o")
    url = "http://127.0.0.1:4181"
    uri = $milvusDb
} | ConvertTo-Json | Set-Content -LiteralPath $runtimePath -Encoding UTF8

$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:4181/health" -TimeoutSec 2
        if ($health.status -eq "ok") {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}
if (-not $ready) {
    Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    throw "Milvus Lite service failed. Check logs/milvus-service.err.log"
}
Write-Host "Milvus Lite is ready: $milvusDb"
