@echo off
title Sentinel ANPR Launcher
echo Starting Sentinel ANPR Backend ^& Frontend...
echo ==============================================

:: Free port 8000 if a previous background instance was running
powershell -Command "Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }" >nul 2>&1

:: Start backend in a new command window
echo [1/2] Starting Backend (Uvicorn on port 8000)...
start "Sentinel Backend" cmd /c ".\venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000"

:: Start frontend in a new command window
echo [2/2] Starting Frontend (Vite)...
cd frontend
start "Sentinel Frontend" cmd /c "npm run dev"
cd ..

echo ==============================================
echo ✅ Both services launched successfully in separate terminals!
echo Backend: http://127.0.0.1:8000
echo Frontend: http://localhost:3000
echo.
echo Close the terminal windows to stop the services.
pause
