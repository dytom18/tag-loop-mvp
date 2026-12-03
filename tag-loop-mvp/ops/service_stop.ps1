function Get-TagLoopServiceSpecs {
    param([string]$ProjectRoot)

    $legacyApp = [regex]::Escape((Join-Path $ProjectRoot "app.py"))
    $jevModel = [regex]::Escape((Join-Path $ProjectRoot "vendor\jev\model\model"))
    $milvusDb = [regex]::Escape((Join-Path $ProjectRoot "data\milvus_lite\tagloop.db"))
    @{
        app = @{
            Name = "Tag Loop"
            Venv = ".venv"
            Marker = ".runtime.json"
            Arguments = '^(?:-m\s+src\.app|(?:\.[\\/])?app\.py|"{0}"|{0})\s+--port\s+417[34]$' -f $legacyApp
        }
        frontend = @{
            Name = "Vue frontend"
            Venv = ".venv"
            Marker = "data\frontend.runtime.json"
            Arguments = '^-m\s+tools\.serve_frontend\s+--port\s+4173$'
        }
        bm25 = @{
            Name = "BM25"
            Venv = ".venv"
            Marker = "data\bm25.runtime.json"
            Arguments = '^-m\s+(?:src\.)?services\.bm25_service\s+--port\s+4180$'
        }
        bge = @{
            Name = "BGE"
            Venv = ".venv-ml"
            Marker = "data\bge.runtime.json"
            Arguments = '^-m\s+(?:src\.)?services\.bge_service\s+--port\s+4182$'
        }
        milvus = @{
            Name = "Milvus HTTP"
            Venv = ".venv-milvus"
            Marker = "data\milvus_service.runtime.json"
            Arguments = '^-m\s+(?:src\.)?services\.milvus_service\s+--port\s+4181(?:\s+--uri\s+(?:\.[\\/]data[\\/]milvus_lite[\\/]tagloop\.db|"{0}"|{0})\s+--dimension\s+768)?$' -f $milvusDb
        }
        jev = @{
            Name = "JEV"
            Executable = "vendor\jev\bin\jev\jev.exe"
            Marker = "data\jev.runtime.json"
            Arguments = '^serve\s+--host\s+127\.0\.0\.1\s+--port\s+8017\s+--model-dir\s+(?:\.\.[\\/]\.\.[\\/]model[\\/]model|"{0}"|{0})\s+--threads\s+\d+$' -f $jevModel
        }
    }
}

function Get-TagLoopProcessArguments {
    param($Process)

    if (-not $Process.ExecutablePath -or -not $Process.CommandLine) {
        return
    }
    $executable = [regex]::Escape($Process.ExecutablePath)
    if ($Process.CommandLine -match ('^\s*(?:"{0}"|{0})\s+(.+?)\s*$' -f $executable)) {
        $Matches[1]
    }
}

function Find-TagLoopServiceProcesses {
    param([string]$ProjectRoot, [hashtable]$Spec, [object[]]$Processes)

    $worker = $null
    if ($Spec.Venv) {
        $venv = Join-Path $ProjectRoot $Spec.Venv
        $launcher = Join-Path $venv "Scripts\python.exe"
        $venvConfig = Join-Path $venv "pyvenv.cfg"
        if (Test-Path -LiteralPath $venvConfig -PathType Leaf) {
            $homeLine = Get-Content -LiteralPath $venvConfig -Encoding UTF8 |
                Where-Object { $_ -match '^home\s*=' } | Select-Object -First 1
            if ($homeLine) {
                $worker = Join-Path (($homeLine -split '=', 2)[1].Trim()) "python.exe"
            }
        }
    } else {
        $launcher = Join-Path $ProjectRoot $Spec.Executable
    }

    $launchers = @($Processes | Where-Object {
        $_.ExecutablePath -ieq $launcher -and (Get-TagLoopProcessArguments $_) -match $Spec.Arguments
    })
    foreach ($process in $launchers) {
        if ($worker) {
            $arguments = Get-TagLoopProcessArguments $process
            $Processes | Where-Object {
                $_.ParentProcessId -eq $process.ProcessId -and
                $_.CreationDate -ge $process.CreationDate -and
                $_.ExecutablePath -ieq $worker -and
                (Get-TagLoopProcessArguments $_) -eq $arguments
            }
        }
        $process
    }
}

function Stop-TagLoopVerifiedProcess {
    param($Process)

    $target = Get-Process -Id $Process.ProcessId -ErrorAction SilentlyContinue
    if (-not $target) {
        return $true
    }
    try {
        # Bind to this process before checking its start time so a recycled PID is never killed.
        $null = $target.Handle
        $ageDifference = ($target.StartTime.ToUniversalTime() - $Process.CreationDate.ToUniversalTime()).TotalMilliseconds
        if ([Math]::Abs($ageDifference) -ge 1 -or $target.HasExited) {
            return $true
        }
        $target.Kill()
        if (-not $target.WaitForExit(2000)) {
            Write-Warning "Process $($Process.ProcessId) did not exit in time."
            return $false
        }
        return $true
    } catch {
        if (-not (Get-Process -Id $Process.ProcessId -ErrorAction SilentlyContinue)) {
            return $true
        }
        Write-Warning "Could not stop verified process $($Process.ProcessId): $($_.Exception.Message)"
        return $false
    } finally {
        $target.Dispose()
    }
}

function Stop-TagLoopServices {
    param([string]$ProjectRoot, [string[]]$Services)

    $specs = Get-TagLoopServiceSpecs $ProjectRoot
    $markers = @{}
    foreach ($service in $Services) {
        $path = Join-Path $ProjectRoot $specs[$service].Marker
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            $markers[$service] = Get-Content -Raw -LiteralPath $path -Encoding UTF8
        }
    }

    # PID files are cleanup records only. Live executable paths and arguments identify targets.
    $processes = @(Get-CimInstance -ClassName Win32_Process -Filter "Name = 'python.exe' OR Name = 'jev.exe'" -ErrorAction Stop)
    $failed = @()
    foreach ($service in $Services) {
        $spec = $specs[$service]
        $targets = @(Find-TagLoopServiceProcesses $ProjectRoot $spec $processes)
        $serviceFailed = $false
        foreach ($process in $targets) {
            if (-not (Stop-TagLoopVerifiedProcess $process)) {
                $serviceFailed = $true
            }
        }
        if ($serviceFailed) {
            $failed += $spec.Name
            continue
        }
        $path = Join-Path $ProjectRoot $spec.Marker
        if ($markers.ContainsKey($service) -and (Test-Path -LiteralPath $path -PathType Leaf)) {
            if ((Get-Content -Raw -LiteralPath $path -Encoding UTF8) -ceq $markers[$service]) {
                Remove-Item -LiteralPath $path -Force
            }
        }
        if ($targets.Count) {
            Write-Host "$($spec.Name) stopped."
        } else {
            Write-Host "No matching $($spec.Name) process was running."
        }
    }
    if ($failed.Count) {
        throw "Could not stop: $($failed -join ', ')."
    }
}
