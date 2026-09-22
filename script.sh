#!/bin/bash
echo "Starting Sentinel ANPR Backend & Frontend..."

# Free port 8000 if occupied
powershell.exe -Command "Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess | ForEach-Object { Stop-Process -Id \$_ -Force -ErrorAction SilentlyContinue }" >/dev/null 2>&1

# Start backend in the background
echo "Starting Backend (Uvicorn on port 8000)..."
./venv/Scripts/python.exe -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

# Start frontend
echo "Starting Frontend (Vite)..."
cd frontend
npm run dev &
FRONTEND_PID=$!

echo "====================================================="
echo "✅ Both services are starting!"
echo "Backend: http://127.0.0.1:8000"
echo "Frontend: http://localhost:3000"
echo "Press Ctrl+C to stop both."
echo "====================================================="

# Wait for user interrupt to kill both
trap "echo 'Stopping services...'; kill $BACKEND_PID $FRONTEND_PID; exit" SIGINT SIGTERM
wait
