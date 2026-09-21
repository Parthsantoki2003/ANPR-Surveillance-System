@echo off
title Sentinel ANPR Backend Server (Port 8000)
echo ===================================================
echo   Starting Sentinel ANPR Backend on http://127.0.0.1:8000
echo   YOLOv8 + EasyOCR Real-time Computer Vision
echo ===================================================
echo.
cd /d "%~dp0"
.\venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
pause
