# Sentinel Live Log Monitor
Write-Host "Streaming Sentinel ANPR backend logs (Press Ctrl+C to exit)..." -ForegroundColor Cyan
Get-Content -Path "$PSScriptRoot\backend.log" -Wait -Tail 30
