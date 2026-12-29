$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Workspace = Split-Path -Parent $Root
$Py = Join-Path (Split-Path -Parent (Split-Path -Parent $Workspace)) ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    $Py = Join-Path $Workspace "..\.venv\Scripts\python.exe"
}
$env:PYTHONPATH = Join-Path $Root "src"
& $Py -X utf8 -B (Join-Path $Root "tools\serve_review.py") --host 127.0.0.1 --port 8525 --open
