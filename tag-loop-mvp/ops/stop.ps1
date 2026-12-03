$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "service_stop.ps1")

Stop-TagLoopServices $root @("frontend", "app", "jev", "bm25", "bge")
