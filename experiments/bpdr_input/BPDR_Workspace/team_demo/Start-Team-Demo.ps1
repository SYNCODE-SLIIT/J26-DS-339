# The team's demo with Component 1 version 2.4: http://127.0.0.1:8765. Builds the copy the first time. -Rebuild takes the newest origin/main known on this computer.
param([ValidateRange(1, 65535)][int]$Port = 8765, [switch]$Rebuild, [switch]$NoOpen)
$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$repo = [IO.Path]::GetFullPath((Join-Path $workspace '..\..\..'))
$packages = Join-Path $workspace '..\.venv\Lib\site-packages'
$python = [IO.Path]::GetFullPath((Join-Path $workspace '..\.venv\Scripts\python.exe'))
$env:PYTHONPATH = Join-Path $repo 'pp1_demo\.venv\Lib\site-packages'      # only for the MIDI package
$works = $false
if (Test-Path -LiteralPath $python) { try { & $python -c "import torch, pyworld, pretty_midi"; $works = ($LASTEXITCODE -eq 0) } catch { } }
if (-not $works) {
    $python = Join-Path $env:USERPROFILE 'J26_demo_python_backup\python.exe'
    $env:PYTHONPATH = "$([IO.Path]::GetFullPath($packages));$env:PYTHONPATH"
    if (-not (Test-Path -LiteralPath $python)) { throw 'No Python was found.' }
}
$copy = Join-Path $PSScriptRoot 'copy'
if ($Rebuild -or -not (Test-Path -LiteralPath (Join-Path $copy 'pp1_demo'))) { & $python -X utf8 -B (Join-Path $PSScriptRoot 'build.py'); if ($LASTEXITCODE -ne 0) { throw 'The copy could not be built.' } }
$env:COMPONENT1_HOME = Join-Path $workspace 'component1_v2'
$env:COMPONENT1_NEXT_PART = Join-Path $copy 'src'
$env:OPENBLAS_NUM_THREADS = '1'
if (-not $NoOpen) { Start-Job { Start-Sleep 12; Start-Process "http://127.0.0.1:$using:Port" } | Out-Null }
Push-Location -LiteralPath $copy
try { & $python -W ignore -X utf8 -B -m pp1_demo.app --port $Port } finally { Pop-Location }
