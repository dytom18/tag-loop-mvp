$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv-milvus\Scripts\python.exe"
$runtimePath = Join-Path $root "data\milvus_service.runtime.json"
$logDir = Join-Path $root "logs"

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker is not installed or not on PATH."
}
if (-not (Test-Path -LiteralPath $python)) {
    throw "Milvus client environment not found. Run .\ops\setup_milvus.ps1 from the project root."
}

Push-Location $root
try {
    docker compose --project-directory $root -f (Join-Path $PSScriptRoot "docker-compose.milvus.yml") up -d
} finally {
    Pop-Location
}

$milvusReady = $false
for ($i = 0; $i -lt 90; $i++) {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:9091/healthz" -TimeoutSec 2
        if ($health -match "OK") {
            $milvusReady = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $milvusReady) {
    throw "Milvus did not become healthy on port 9091."
}

try {
    $serviceHealth = Invoke-RestMethod -Uri "http://127.0.0.1:4181/health" -TimeoutSec 2
} catch {
    $serviceHealth = $null
}
if (-not $serviceHealth) {
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $process = Start-Process `
        -FilePath $python `
        -ArgumentList @("-m", "src.services.milvus_service", "--port", "4181") `
        -WorkingDirectory $root `
        -RedirectStandardOutput (Join-Path $logDir "milvus-service.out.log") `
        -RedirectStandardError (Join-Path $logDir "milvus-service.err.log") `
        -WindowStyle Hidden `
        -PassThru
    @{
        pid = $process.Id
        started_at = (Get-Date).ToString("o")
        url = "http://127.0.0.1:4181"
    } | ConvertTo-Json | Set-Content -LiteralPath $runtimePath -Encoding UTF8
}

$serviceReady = $false
for ($i = 0; $i -lt 40; $i++) {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:4181/health" -TimeoutSec 2
        if ($health.status -eq "ok") {
            $serviceReady = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}
if (-not $serviceReady) {
    throw "Milvus HTTP service failed to start. Check logs/milvus-service.err.log"
}

Write-Host "Milvus and dense retrieval service are ready."
