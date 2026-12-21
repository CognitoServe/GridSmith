# Start local Three.js 3D replay server with one command (no external CDN needed)
$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "Serving 3D demo from $dir on http://localhost:8000 ..."
Write-Host "CLAIM LABEL: Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."
Start-Process "http://localhost:8000"
python -m http.server 8000 --directory "$dir"
