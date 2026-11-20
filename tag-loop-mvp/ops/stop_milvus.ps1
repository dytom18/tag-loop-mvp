$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "service_stop.ps1")

Stop-TagLoopServices $root @("milvus")

Push-Location $root
try {
    docker compose --project-directory $root -f (Join-Path $PSScriptRoot "docker-compose.milvus.yml") down
} finally {
    Pop-Location
}
