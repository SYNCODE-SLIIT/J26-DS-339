# Makes the two PDFs from the pages that build_panel.py wrote
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
$profileDir = Join-Path $env:TEMP 'component1_pdf_profile'
foreach ($f in (Join-Path $root 'Component1_Panel_Slides'), ([IO.Path]::GetFullPath((Join-Path $root '..\documentation\Component1_Explained')))) {
    $url = ([Uri]"$f.html").AbsoluteUri
    Start-Process $edge -Wait -ArgumentList '--headless', '--disable-gpu', "--user-data-dir=`"$profileDir`"", '--no-pdf-header-footer', "--print-to-pdf=`"$f.pdf`"", $url
}
