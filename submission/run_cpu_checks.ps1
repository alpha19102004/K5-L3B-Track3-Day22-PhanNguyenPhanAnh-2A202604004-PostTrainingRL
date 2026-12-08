# Run from PowerShell: .\submission\run_cpu_checks.ps1
# This checks the CPU submission without downloading packages or using a GPU.
$ErrorActionPreference = 'Stop'
$labRepoRoot = Split-Path -Parent $PSScriptRoot
$labPython = Join-Path $labRepoRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $labPython)) {
    $labPython = Join-Path $labRepoRoot '.venv/bin/python.exe'
}
if (-not (Test-Path -LiteralPath $labPython)) {
    $labPython = (Get-Command python -ErrorAction Stop).Source
}

function Invoke-LabPython {
    param([string[]]$LabArguments)
    & $labPython @LabArguments
    if ($LASTEXITCODE -ne 0) {
        throw ('CPU check failed: python ' + ($LabArguments -join ' '))
    }
}

$labPreviousUtf8 = $env:PYTHONUTF8
Push-Location -LiteralPath $labRepoRoot
try {
    $env:PYTHONUTF8 = '1'
    Invoke-LabPython -LabArguments @('run.py', 'check', 'CP0')
    Invoke-LabPython -LabArguments @('run.py', 'make-data', '--seed', '22')
    foreach ($labCheckpoint in @('CP1', 'CP2', 'CP3', 'CP4')) {
        Invoke-LabPython -LabArguments @('run.py', 'check', $labCheckpoint)
    }
    Invoke-LabPython -LabArguments @('run.py', 'test')
    Invoke-LabPython -LabArguments @('-m', 'pytest', 'submission/stretch', '-q')
    Invoke-LabPython -LabArguments @('submission/run_cpu_math.py')
    Invoke-LabPython -LabArguments @('evaluate.py', '--out', 'results/score_public.json')
    Invoke-LabPython -LabArguments @('run.py', 'check', 'CP5')
    Invoke-LabPython -LabArguments @('run.py', 'submit-check', '--cpu-only')
    Write-Output 'All CPU submission checks completed.'
}
finally {
    $env:PYTHONUTF8 = $labPreviousUtf8
    Pop-Location
}
