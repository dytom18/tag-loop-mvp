$ErrorActionPreference = "Stop"
$mvpRoot = Split-Path -Parent $PSScriptRoot
$pilotInstall = Test-Path -LiteralPath (Join-Path $mvpRoot 'RELEASE-MANIFEST.json') -PathType Leaf
if ($pilotInstall) {
    $env:TAGLOOP_PILOT = '1'
}
$python = Join-Path $mvpRoot ".venv\Scripts\python.exe"
$jevExe = Join-Path $mvpRoot "vendor\jev\bin\jev\jev.exe"
$jevModel = Join-Path $mvpRoot "vendor\jev\model\model"
$jevUrl = "http://127.0.0.1:8017"
$runtimePath = Join-Path $mvpRoot ".runtime.json"
$jevRuntimePath = Join-Path $mvpRoot "data\jev.runtime.json"
$logDir = Join-Path $mvpRoot "logs"
$url = "http://127.0.0.1:4174"
$frontendUrl = "http://127.0.0.1:4173"
$bm25Url = "http://127.0.0.1:4180"
$milvusServiceUrl = "http://127.0.0.1:4181"
$bgeServiceUrl = "http://127.0.0.1:4182"
$bm25RuntimePath = Join-Path $mvpRoot "data\bm25.runtime.json"

function Start-TagLoopFrontend {
    if (-not (Test-Path -LiteralPath (Join-Path $mvpRoot 'frontend/dist/index.html'))) {
        throw 'Frontend build missing. In frontend run npm ci and npm run build first.'
    }
    try { $page = Invoke-WebRequest -UseBasicParsing -Uri $frontendUrl -TimeoutSec 2 } catch { $page = $null }
    if ($page) {
        if ($page.Content -notmatch '/assets/app.js') { throw 'Port 4173 has an old or different service. Stop it before starting the Vue frontend.' }
        return
    }
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $frontend = Start-Process -FilePath $python -ArgumentList @('-m', 'tools.serve_frontend', '--port', '4173') `
        -WorkingDirectory $mvpRoot -RedirectStandardOutput (Join-Path $logDir 'frontend.out.log') `
        -RedirectStandardError (Join-Path $logDir 'frontend.err.log') -WindowStyle Hidden -PassThru
    @{ pid = $frontend.Id; url = $frontendUrl; started_at = (Get-Date).ToString('o') } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $mvpRoot 'data/frontend.runtime.json') -Encoding UTF8
    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        try { $null = Invoke-WebRequest -UseBasicParsing -Uri $frontendUrl -TimeoutSec 2; return } catch { Start-Sleep -Milliseconds 250 }
    }
    Stop-Process -Id $frontend.Id -ErrorAction SilentlyContinue
    throw 'Vue frontend did not start. See logs/frontend.err.log.'
}

if (-not (Test-Path -LiteralPath $python)) {
    throw "Virtual environment not found. Follow README.md to install dependencies."
}

New-Item -ItemType Directory -Force -Path (Join-Path $mvpRoot 'data') | Out-Null
if ($pilotInstall) {
    try { $current = Invoke-RestMethod -Uri "$url/health" -TimeoutSec 2 } catch { $current = $null }
    if ($current -and $current.pilot_root -ine $mvpRoot) {
        throw "Port 4174 belongs to another installation. Stop it before starting this pilot."
    }
}

if (-not $pilotInstall) {
    try {
        $bm25Health = Invoke-RestMethod -Uri "$bm25Url/health" -TimeoutSec 2
    } catch {
        $bm25Health = $null
    }
    if (-not $bm25Health) {
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
        $bm25Process = Start-Process `
            -FilePath $python `
            -ArgumentList @("-m", "src.services.bm25_service", "--port", "4180") `
            -WorkingDirectory $mvpRoot `
            -RedirectStandardOutput (Join-Path $logDir "bm25.out.log") `
            -RedirectStandardError (Join-Path $logDir "bm25.err.log") `
            -WindowStyle Hidden `
            -PassThru
        @{
            pid = $bm25Process.Id
            started_at = (Get-Date).ToString("o")
            url = $bm25Url
        } | ConvertTo-Json | Set-Content -LiteralPath $bm25RuntimePath -Encoding UTF8
        $bm25Ready = $false
        for ($i = 0; $i -lt 40; $i++) {
            try {
                $null = Invoke-RestMethod -Uri "$bm25Url/health" -TimeoutSec 2
                $bm25Ready = $true
                break
            } catch {
                Start-Sleep -Milliseconds 250
            }
        }
        if (-not $bm25Ready) {
            Stop-Process -Id $bm25Process.Id -Force -ErrorAction SilentlyContinue
            throw "BM25 service failed to start. Check logs/bm25.err.log"
        }
    }
    $env:TAGLOOP_BM25_URL = $bm25Url

    $milvusPython = Join-Path $mvpRoot ".venv-milvus\Scripts\python.exe"
    $milvusLiteDb = Join-Path $mvpRoot "data\milvus_lite\tagloop.db"
    if (
        (Test-Path -LiteralPath $milvusPython) -and
        (Test-Path -LiteralPath $milvusLiteDb)
    ) {
        try {
            $milvusHealth = Invoke-RestMethod -Uri "$milvusServiceUrl/health" -TimeoutSec 2
        } catch {
            $milvusHealth = $null
        }
        if (-not $milvusHealth) {
            & (Join-Path $PSScriptRoot "start_milvus_lite.ps1")
        }
    }

    try {
        $milvusHealth = Invoke-RestMethod -Uri "$milvusServiceUrl/health" -TimeoutSec 2
        if ($milvusHealth.status -eq "ok") {
            $env:TAGLOOP_MILVUS_URL = $milvusServiceUrl
        }
    } catch {
        Remove-Item Env:TAGLOOP_MILVUS_URL -ErrorAction SilentlyContinue
    }

    $bgePython = Join-Path $mvpRoot ".venv-ml\Scripts\python.exe"
    if (Test-Path -LiteralPath $bgePython) {
        try {
            $bgeHealth = Invoke-RestMethod -Uri "$bgeServiceUrl/health" -TimeoutSec 3
        } catch {
            $bgeHealth = $null
        }
        if (-not $bgeHealth) {
            & (Join-Path $PSScriptRoot "start_bge.ps1")
        }
    }

    try {
        $bgeHealth = Invoke-RestMethod -Uri "$bgeServiceUrl/health" -TimeoutSec 3
        if ($bgeHealth.running) {
            $env:TAGLOOP_BGE_URL = $bgeServiceUrl
        }
    } catch {
        Remove-Item Env:TAGLOOP_BGE_URL -ErrorAction SilentlyContinue
    }
}

try {
    $jevHealth = Invoke-RestMethod -Uri "$jevUrl/health" -TimeoutSec 2
} catch {
    $jevHealth = $null
}

if (-not $jevHealth) {
    if (-not (Test-Path -LiteralPath $jevExe)) {
        throw "JEV executable not found: $jevExe"
    }
    if (-not (Test-Path -LiteralPath $jevModel)) {
        throw "JEV model directory not found: $jevModel"
    }
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $jevProcess = Start-Process `
        -FilePath $jevExe `
        -ArgumentList @(
            "serve",
            "--host", "127.0.0.1",
            "--port", "8017",
            "--model-dir", "..\..\model\model",
            "--threads", "4"
        ) `
        -WorkingDirectory (Split-Path $jevExe) `
        -RedirectStandardOutput (Join-Path $logDir "jev.out.log") `
        -RedirectStandardError (Join-Path $logDir "jev.err.log") `
        -WindowStyle Hidden `
        -PassThru
    @{
        pid = $jevProcess.Id
        started_at = (Get-Date).ToString("o")
        url = $jevUrl
    } | ConvertTo-Json | Set-Content -LiteralPath $jevRuntimePath -Encoding UTF8

    $jevReady = $false
    for ($i = 0; $i -lt 50; $i++) {
        try {
            $null = Invoke-RestMethod -Uri "$jevUrl/health" -TimeoutSec 2
            $jevReady = $true
            break
        } catch {
            Start-Sleep -Milliseconds 400
        }
    }
    if (-not $jevReady) {
        Stop-Process -Id $jevProcess.Id -Force -ErrorAction SilentlyContinue
        throw "JEV failed to start. Check logs/jev.err.log"
    }
} elseif (-not (Test-Path -LiteralPath $jevRuntimePath)) {
    $runningJev = Get-Process -Name "jev" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Path -and
            $_.Path.StartsWith($mvpRoot, [StringComparison]::OrdinalIgnoreCase)
        } |
        Select-Object -First 1
    if ($runningJev) {
        @{
            pid = $runningJev.Id
            started_at = $runningJev.StartTime.ToString("o")
            url = $jevUrl
        } | ConvertTo-Json | Set-Content -LiteralPath $jevRuntimePath -Encoding UTF8
    }
}

try {
    $health = Invoke-RestMethod -Uri "$url/health" -TimeoutSec 2
} catch {
    $health = $null
}

if ($health) {
    if ($pilotInstall -and $health.pilot_root -ine $mvpRoot) {
        throw "Port 4174 belongs to another installation. Stop it before starting this pilot."
    }
    Start-TagLoopFrontend
    Write-Host "Tag Loop is already running: $frontendUrl"
    if ($env:TAGLOOP_SKIP_BROWSER -ne "true") {
        try {
            Start-Process $frontendUrl
        } catch {
            Write-Host "Open this URL in your browser: $frontendUrl"
        }
    }
    exit 0
}

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$server = Start-Process `
    -FilePath $python `
    -ArgumentList @("-m", "src.app", "--port", "4174") `
    -WorkingDirectory $mvpRoot `
    -RedirectStandardOutput (Join-Path $logDir "mvp.out.log") `
    -RedirectStandardError (Join-Path $logDir "mvp.err.log") `
    -WindowStyle Hidden `
    -PassThru

@{
    pid = $server.Id
    started_at = (Get-Date).ToString("o")
    url = $url
} | ConvertTo-Json | Set-Content -LiteralPath $runtimePath -Encoding UTF8

$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    try {
        $null = Invoke-RestMethod -Uri "$url/health" -TimeoutSec 2
        $ready = $true
        break
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

if (-not $ready) {
    Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
    throw "MVP failed to start. Check logs/mvp.err.log"
}

Start-TagLoopFrontend
Write-Host "Tag Loop is running: $frontendUrl"
if ($env:TAGLOOP_SKIP_BROWSER -ne "true") {
    try {
        Start-Process $frontendUrl
    } catch {
        Write-Host "Open this URL in your browser: $frontendUrl"
    }
}

