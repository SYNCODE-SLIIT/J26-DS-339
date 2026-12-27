# Opens the Tune Helper trial page (http://127.0.0.1:8528). Uses the project's Python, or the tested copy if that one is gone.
param([ValidateRange(1, 65535)][int]$Port = 8528, [switch]$NoOpen)
$ErrorActionPreference = 'Stop'
$python = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'))
$works = $false
if (Test-Path -LiteralPath $python) { try { & $python -c "import torch" ; $works = ($LASTEXITCODE -eq 0) } catch { } }
if (-not $works) {
    $python = Join-Path $env:USERPROFILE 'J26_demo_python_backup\python.exe'
    $env:PYTHONPATH = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\.venv\Lib\site-packages'))
    if (-not (Test-Path -LiteralPath $python)) { throw 'No Python was found. See component1\README.md, Install.' }
}
$env:PYTHONPATH = (Join-Path $PSScriptRoot '..\component1') + $(if ($env:PYTHONPATH) { ';' + $env:PYTHONPATH })
$env:OPENBLAS_NUM_THREADS = '1'
Push-Location -LiteralPath $PSScriptRoot
$more = @(); if (-not $NoOpen) { $more = @('--open') }
try { & $python -W ignore -X utf8 -B -m tune_helper.app --port $Port @more } finally { Pop-Location }
