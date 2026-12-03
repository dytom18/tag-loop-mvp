$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$hf = Join-Path $root ".venv-ml\Scripts\hf.exe"
$modelDir = Join-Path $root "models\reason_base\Qwen2.5-0.5B-Instruct"
$files = @(
    "config.json", "generation_config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE"
)

if (-not (Test-Path -LiteralPath $hf)) {
    throw "Install the local ML environment with .\ops\setup_bge.ps1 first."
}

& $hf download Qwen/Qwen2.5-0.5B-Instruct @files `
    --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir $modelDir
if ($LASTEXITCODE -ne 0) {
    throw "Reason model download failed."
}
foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath (Join-Path $modelDir $file) -PathType Leaf)) {
        throw "Reason model file is missing: $file"
    }
}
Write-Host "Reason model files are ready: $modelDir"
