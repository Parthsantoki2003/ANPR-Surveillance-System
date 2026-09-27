@echo off
title Claude Code (Free NVIDIA NIM) — Hackathon Project
color 0B
cls
echo ==============================================================================
echo       CLAUDE CODE CLI — CONNECTED TO FREE NVIDIA NIM PROXY (:8082)
echo ==============================================================================
echo.
echo Target Project: %~dp0
echo.

:: 1. Check if the free-claude-code proxy is running on port 8082
powershell -NoProfile -Command "if (-not (Get-NetTCPConnection -LocalPort 8082 -State Listen -ErrorAction SilentlyContinue)) { exit 1 }" >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] Proxy server on port 8082 is not detected!
    start "" "C:\Claude Code\free-claude-code\start_proxy.bat"
    powershell -nop -c "Start-Sleep -Seconds 4" >nul 2>&1
)

:: 2. Set environment variables to route Claude Code to local proxy
set ANTHROPIC_AUTH_TOKEN=freecc
set ANTHROPIC_BASE_URL=http://localhost:8082
set ANTHROPIC_API_KEY=freecc

:: 3. Launch Claude Code inside c:\Hackathon
cd /d "%~dp0"
echo Launching Claude Code in %CD% ...
echo.
claude

pause
