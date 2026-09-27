@echo off
title SENTINEL — Stop Local Services
color 0C
cls
echo ==============================================================================
echo                 SENTINEL — STOPPING LOCAL SERVICES
echo ==============================================================================
echo.
echo Stopping local processes on ports 8000 (Backend) and 3000 (Frontend)...

powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000,3000 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }" >nul 2>&1

taskkill /f /im uvicorn.exe >nul 2>&1
taskkill /f /im vite.cmd >nul 2>&1

echo.
echo [OK] Sentinel local processes stopped successfully.
echo.
powershell -nop -c "Start-Sleep -Seconds 2" >nul 2>&1
