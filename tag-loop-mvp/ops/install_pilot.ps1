param(
    [string]$Python = 'python.exe',
    [Parameter(Mandatory=$true)][string]$JevBinDir,
    [Parameter(Mandatory=$true)][string]$JevModelDir,
    [string]$Wheelhouse
)

$ErrorActionPreference = 'Stop'
$pilotRoot = Split-Path -Parent $PSScriptRoot
$release = Join-Path $pilotRoot 'RELEASE-MANIFEST.json'
if (!(Test-Path -LiteralPath $release -PathType Leaf)) {
    throw 'Extract the pilot release ZIP into a new directory before running this installer.'
}

$binFiles = @{
    'jev.exe' = 'CB2021B89D4877C427E411E138FED6A832A155B511E9576982D5AE08664852C4'
    'LICENSE' = 'A5F887E0CEEBBB3B70549346AA65FE93B77AB7E442AAFA65E8C1DE776117853B'
    'openvino_intel_cpu_plugin.dll' = '90E9B5D13CC77889DEEF52F9E89232A98BA74F1B57D160298F6425D6472A80E9'
    'openvino_ir_frontend.dll' = 'CEBA89FB912BBDE7AF568085C1D43DA2EC177DECE9C5A9E27E4B9BBA519A5788'
    'openvino.dll' = '6AD347D8449E0F1A3DD50B31CE87D265A499C4574DE98220A201BF651EC90A7C'
    'tbb12.dll' = '2FC100E53171B1C02DD7935EB4CF39E4C0FFD5CCF556CD2924F2AF7B97CBF3DA'
    'tbbbind_2_5.dll' = '7EDA9FED8E88F8FB3FBF1062387C34683F7A62CE04496769DF42E795F45F2613'
    'tbbmalloc.dll' = '89BE2DA4ED496F470066C988438D35F8201EE7E089505D51A010574254495EAC'
    'THIRD_PARTY_NOTICES.md' = '513BBE05354E27CF2DC798533D9A7DF8D715D71DCBDBF111B612162D90A080AC'
}
$modelFiles = @{
    'model.json' = '8D1D4D40D23FC0D8FD4DCD8136B3D591C8DE3C25A6DF16E3668F65301CC42181'
    'openvino_model.bin' = '413B40A85163260E4CD9DFE278E5E068F343920BC9E08741D53659CA39FECB81'
    'openvino_model.xml' = '59B4DFDFA5F8EBFD8C400D8A8B464B34DB2EA2038665E78A71361A6B532E1E79'
    'tokenizer.gguf' = '9E15E73E12C6FE6EB9AF58D15F6DBC7A8563331947232D0B10158AA8E9832949'
    'tokenizer.json' = '3E065A558A034185FE299917B398685C1FACD0169A9EEA1E629EB30C171FED81'
}
$assets = @(
    @{ Input=(Resolve-Path -LiteralPath $JevBinDir).Path; Target=(Join-Path $pilotRoot 'vendor\jev\bin\jev'); Files=$binFiles },
    @{ Input=(Resolve-Path -LiteralPath $JevModelDir).Path; Target=(Join-Path $pilotRoot 'vendor\jev\model\model'); Files=$modelFiles }
)
foreach ($asset in $assets) {
    foreach ($name in $asset.Files.Keys) {
        $source = Join-Path $asset.Input $name
        if (!(Test-Path -LiteralPath $source -PathType Leaf) -or
            (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne $asset.Files[$name]) {
            throw "Missing or different pilot asset: $source"
        }
        $existing = Join-Path $asset.Target $name
        if ((Test-Path -LiteralPath $existing) -and
            (Get-FileHash -LiteralPath $existing -Algorithm SHA256).Hash -ne $asset.Files[$name]) {
            throw "An existing pilot asset would be overwritten: $existing"
        }
    }
}

Push-Location $pilotRoot
try {
    & $Python -c "import struct, sys; sys.exit(0 if sys.platform == 'win32' and sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8 else 1)"
    if ($LASTEXITCODE -ne 0) { throw 'Install Windows x64 Python 3.12 and pass its executable via -Python.' }
    & $Python -B -m tools.build_pilot_release --verify-dir $pilotRoot
    if ($LASTEXITCODE -ne 0) { throw 'The release package failed verification.' }

    $pilotPython = Join-Path $pilotRoot '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $pilotPython -PathType Leaf)) {
        & $Python -m venv (Join-Path $pilotRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Creating the Python environment failed.' }
    }
    $pipArgs = @('install', '--disable-pip-version-check', '-r', (Join-Path $PSScriptRoot 'requirements\requirements-pilot.lock'))
    if ($Wheelhouse) { $pipArgs += @('--no-index', '--find-links', (Resolve-Path -LiteralPath $Wheelhouse).Path) }
    & $pilotPython -m pip @pipArgs
    if ($LASTEXITCODE -ne 0) { throw 'Installing the pinned pilot dependencies failed.' }
    & $pilotPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'The installed dependencies failed validation.' }
    foreach ($asset in $assets) {
        New-Item -ItemType Directory -Force -Path $asset.Target | Out-Null
        foreach ($name in $asset.Files.Keys) {
            $destination = Join-Path $asset.Target $name
            if (!(Test-Path -LiteralPath $destination)) {
                Copy-Item -LiteralPath (Join-Path $asset.Input $name) -Destination $destination
            }
        }
    }
    $licenseSource = Join-Path $JevBinDir 'licenses'
    $licenseTarget = Join-Path $assets[0].Target 'licenses'
    if ((Test-Path -LiteralPath $licenseSource -PathType Container) -and !(Test-Path -LiteralPath $licenseTarget)) {
        Copy-Item -LiteralPath $licenseSource -Destination $licenseTarget -Recurse
    }
    Write-Host 'Pilot installed. Run start.bat and open http://127.0.0.1:4173/.'
} finally {
    Pop-Location
}
