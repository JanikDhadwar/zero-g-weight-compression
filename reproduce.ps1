$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = '.\.venv\Scripts\python.exe'
function Run-ZeroG {
    & $python @args
    if ($LASTEXITCODE) { throw "Experiment failed: $args" }
}
$env:ZG_QUALITY = '0'
$env:ZG_STEPS = '24'
$env:ZG_TAG = ''
Run-ZeroG analyze.py
foreach ($model in 'model','qwen4b') {
    foreach ($mode in 'dense','packed','vector') {
        Run-ZeroG bench.py $model $mode
    }
}
Run-ZeroG layer_bench.py
$env:ZG_STEPS = '64'
foreach ($case in 'dense-a','selective-a','selective-b','dense-b') {
    $mode,$tag = $case.Split('-')
    $env:ZG_TAG = "-$tag"
    Run-ZeroG bench.py qwen4b $mode
}

$env:ZG_QUALITY = '1'
foreach ($mode in 'dense','selective') {
    Run-ZeroG bench.py qwen4b $mode
}
