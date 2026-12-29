param([ValidateRange(1, 65535)][int]$Port = 8526)
$ErrorActionPreference = 'Stop'
$python = Join-Path ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))) '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "The Python environment is missing at: $python" }
Push-Location -LiteralPath (Join-Path $PSScriptRoot 'bpdr_sts')
try { & $python -X utf8 -B -W ignore tools/listen_app.py --port $Port --open } finally { Pop-Location }
