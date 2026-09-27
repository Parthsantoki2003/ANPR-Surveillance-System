@echo off
title SENTINEL — Local Command Center Launcher
color 0A
cls
echo ==============================================================================
echo        SENTINEL — REAL-TIME ANPR COMMAND CENTER (LOCAL LAUNCHER)
echo ==============================================================================
echo.

:: 1. Navigate to script directory
cd /d "%~dp0"

:: 2. Check if Docker is holding ports 8000 or 3000, and pause conflicting containers if running
echo [1/4] Checking for Docker port conflicts...
docker stop sentinel-frontend sentinel-backend >nul 2>&1

:: 3. Free ports 8000 and 3000 from any orphaned local processes
echo [2/4] Ensuring ports 8000 (Backend) and 3000 (Frontend) are clear...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000,3000 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }" >nul 2>&1

:: 4. Verify Virtual Environment
if not exist ".\venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .\venv\Scripts\python.exe!
    echo Please make sure your virtual environment is set up.
    pause
    exit /b 1
)

:: 5. Launch Backend in its own dedicated terminal
echo [3/4] Launching FastAPI Backend (Port 8000, CUDA/GPU YOLOv8 + ANPR)...
start "SENTINEL — Backend (FastAPI + YOLOv8 + OCR)" cmd /k "cd /d "%~dp0backend" && title SENTINEL [BACKEND :8000] && color 0B && "..\venv\Scripts\python.exe" -m uvicorn main:app --env-file .env --host 127.0.0.1 --port 8000"

:: 6. Launch Frontend in its own dedicated terminal
echo [4/4] Launching React Dashboard (Vite on Port 3000)...
start "SENTINEL — Frontend (React Dashboard)" cmd /k "cd /d "%~dp0frontend" && title SENTINEL [FRONTEND :3000] && color 0D && npm run dev"

echo.
echo ==============================================================================
echo [SUCCESS] Both Sentinel services are starting in separate terminal windows!
echo.
echo   * Backend API:       http://127.0.0.1:8000
echo   * API Documentation: http://127.0.0.1:8000/docs
echo   * Frontend UI:       http://localhost:3000
echo.
echo Waiting 4 seconds for neural models to warm up, then opening browser...
echo ==============================================================================

powershell -nop -c "Start-Sleep -Seconds 4" >nul 2>&1
start http://localhost:3000

echo.
echo Keep the backend and frontend terminal windows open while using Sentinel.
echo To stop everything, close those windows or run 'stop_local.bat'.
echo.
pause
