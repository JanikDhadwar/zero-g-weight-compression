$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
if (-not (Test-Path .venv/Scripts/python.exe)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE) { throw 'Could not create local Python environment' }
}
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE) { throw 'Local CUDA PyTorch install failed' }
& $python -m pip install --no-cache-dir -r requirements-lock.txt
if ($LASTEXITCODE) { throw 'Local dependency install failed' }
$origins = @{
    model = 'HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
    qwen4b = 'Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c'
}
foreach ($entry in (Get-Content model-hashes.json -Raw | ConvertFrom-Json)) {
    $target = $entry.file
    $dir = Split-Path $target -Parent
    $file = Split-Path $target -Leaf
    New-Item -ItemType Directory -Force $dir | Out-Null
    if (-not (Test-Path -LiteralPath $target)) {
        curl.exe --fail --location --silent --show-error --retry 2 "https://huggingface.co/$($origins[$dir])/$file" -o "$target.partial"
        if ($LASTEXITCODE) { throw "Download failed for $target" }
        if ((Get-FileHash -LiteralPath "$target.partial").Hash -ne $entry.Hash) { throw "Download checksum mismatch for $target" }
        Move-Item -LiteralPath "$target.partial" -Destination $target
    }
    if ((Get-FileHash -LiteralPath $target).Hash -ne $entry.Hash) { throw "Checksum mismatch for $target" }
}
