$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Url = "http://127.0.0.1:8530/"
function Test-App { try { (Invoke-WebRequest $Url -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { $false } }
if (-not (Test-App)) {
    $Start = [IO.Path]::GetFullPath((Join-Path $Root "..\component1_v2\Run-Component1.ps1"))
    Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$Start`" -NoOpen" -WindowStyle Minimized
    foreach ($i in 1..60) { if (Test-App) { break }; Start-Sleep 1 }
}
if (Test-App) { Write-Host "The app is ready: $Url" } else { Write-Host "The app did not start. The slides still work." }
if ($args -notcontains "-NoOpen") { Start-Process (Join-Path $Root "Component1_Panel_Slides.html") }
