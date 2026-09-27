# Claude Code PowerShell Launcher
$Host.UI.RawUI.WindowTitle = "Claude Code (Free NVIDIA NIM) - Hackathon"

# 1. Check if the free-claude-code proxy is running on port 8082
$listening = Get-NetTCPConnection -LocalPort 8082 -State Listen -ErrorAction SilentlyContinue
if (-not $listening) {
    Write-Host "[WARNING] Proxy server on port 8082 is not detected!" -ForegroundColor Yellow
    Write-Host "Starting free-claude-code proxy server in background..." -ForegroundColor Cyan
    Start-Process -FilePath "C:\Claude Code\free-claude-code\start_proxy.bat"
    Start-Sleep -Seconds 4
}

# 2. Set environment variables in current PowerShell session
$env:ANTHROPIC_AUTH_TOKEN = "freecc"
$env:ANTHROPIC_BASE_URL = "http://localhost:8082"
$env:ANTHROPIC_API_KEY = "freecc"

Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "       CLAUDE CODE CLI - CONNECTED TO FREE NVIDIA NIM PROXY (:8082)           " -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "Base URL: $env:ANTHROPIC_BASE_URL" -ForegroundColor Green
Write-Host "Target Directory: $PSScriptRoot" -ForegroundColor Green
Write-Host ""

Set-Location $PSScriptRoot
claude
