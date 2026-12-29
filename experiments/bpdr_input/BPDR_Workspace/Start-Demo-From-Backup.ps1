# Use only if Show-Panel.ps1 cannot start because Codex's Python folder is gone. Starts the same demo app with the copied Python.
param([ValidateRange(1, 65535)][int]$Port = 8525, [switch]$NoOpen)
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot 'bpdr_sts'
$python = Join-Path $env:USERPROFILE 'J26_demo_python_backup\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "The copied Python is missing at: $python" }
$packages = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.venv\Lib\site-packages'))
$env:PYTHONPATH = "$(Join-Path $root 'src');$packages"
$env:OPENBLAS_NUM_THREADS = '1'
Push-Location -LiteralPath $root
$more = @(); if (-not $NoOpen) { $more = @('--open') }
try { & $python -X utf8 -B tools\serve_review.py --port $Port @more } finally { Pop-Location }
