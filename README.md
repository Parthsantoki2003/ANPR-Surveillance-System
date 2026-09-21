# 🛰️ Sentinel ANPR & Multi-Camera Vehicle Tracking Grid

[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.2+-61DAFB?logo=react)](https://react.dev)
[![Leaflet](https://img.shields.io/badge/Leaflet-1.9+-199900?logo=leaflet)](https://leafletjs.com)
[![PostGIS](https://img.shields.io/badge/PostGIS-15--3.3-336791?logo=postgresql)](https://postgis.net)
[![Redis](https://img.shields.io/badge/Redis-7.x-DC382D?logo=redis)](https://redis.io)
[![Kafka](https://img.shields.io/badge/Kafka-7.5-231F20?logo=apachekafka)](https://kafka.apache.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0-FF6F00)](https://langchain-ai.github.io/langgraph/)
[![Build & Tests](https://img.shields.io/badge/Tests-16%2F16%20Passed-22c55e)](#automated-testing)

An enterprise-grade, high-throughput Automatic Number Plate Recognition (ANPR), route reconstruction, and threat alerting platform integrating the **Sentinel Camera Grid**, **Apache Kafka**, **PostgreSQL + PostGIS**, **Redis**, **LangGraph Multi-Agent Orchestration**, and a **React 18 Leaflet GIS Dashboard**.

---

## 🏛️ Architecture & System Design

```
Sentinel Camera Grid (RTSP over TCP / HLS) ──> Video Worker (Monotonic PTS)
                                                      │
                                                      ▼
                                           Kafka Stream ('anpr-events')
                                                      │
                                                      ▼
                                          LangGraph 5-Agent Supervisor
                             ┌────────────────────────┼────────────────────────┐
                             ▼                        ▼                        ▼
                   Plate Extraction & Normalizer   Redis O(1) Hot Watchlist  PostGIS Route Tracing
                             │                        │                        │
                             └────────────────────────┼────────────────────────┘
                                                      ▼
                                          Dynamic Threat Scoring & Alerts
                                                      │
                                                      ▼
                                            FastAPI Backend & SSE
                                                      │
                                                      ▼
                                         React 18 Leaflet GIS Command Center
```

* 📖 **Full System Architecture**: See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
* 🏆 **Hackathon Criteria Mapping**: See [docs/EVALUATION_MAPPING.md](docs/EVALUATION_MAPPING.md)
* ⏱️ **5-Minute Judge Demo Script**: See [docs/DEMO_WALKTHROUGH.md](docs/DEMO_WALKTHROUGH.md)
* ⚡ **Edge Processing Guide (Bonus B2)**: See [docs/edge-deployment.md](docs/edge-deployment.md)

---

## 🚀 Quick Start Guide

### Option 1: Complete Stack via Docker Compose
```bash
# 1. Start all infrastructure services
docker-compose up -d

# 2. Verify system health
curl http://localhost:8000/api/health

# 3. Open dashboard in browser
http://localhost:3000
```

### Option 2: Local Developer Run (Windows / Linux / macOS)

#### 1. Setup Backend
```bash
# Create virtual environment & activate
python -m venv venv
.\venv\Scripts\activate      # On Linux/macOS: source venv/bin/activate

# Install dependencies
pip install -r backend/requirements.txt

# Start FastAPI server
uvicorn backend.main:app --reload --port 8000
```

#### 2. Setup Frontend
```bash
cd frontend
npm install
npm run dev                  # Dashboard runs on http://localhost:3000
```

---

## 🧪 Automated Testing & Verification

### Run Automated Unit & Pipeline Tests (16 Tests)
```bash
.\venv\Scripts\pytest.exe -v backend/tests/
```
All 16 tests verify camera registration, watchlist operations, route reconstruction, CSV export, YOLOv9 frame processing, OCR text cleaning, and the 5-Agent LangGraph supervisor.

### Run Automated End-to-End Verification (7 Checks)
```bash
.\venv\Scripts\python.exe backend/tests/verify_e2e.py
```
Simulates full end-to-end integration: health probing $\to$ camera registration $\to$ watchlist hot-cache entry $\to$ 3-camera transit sightings $\to$ geospatial path reconstruction $\to$ LangGraph alert dispatch $\to$ Criterion 01 compliant CSV export.

---

## 🎮 Running the Grid Transit Simulator

To test or demo vehicles driving across cameras in real-time without physical cameras:
```bash
# Simulates vehicle GJ05ST9999 driving past cam01 -> cam02 -> cam03 -> cam04 -> cam08
.\venv\Scripts\python.exe backend/workers/simulator.py --plate GJ05ST9999 --delay 2.0
```
Watch the live alert trigger on the dashboard and the route polyline plot dynamically on the GIS map!

---

## 🔑 Sentinel Integrator's Guide Compliance

* **Forced RTSP over TCP**: Enforces `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"` to eliminate UDP packet loss and corrupt frames across firewalls.
* **Monotonic PTS Timing**: All timing and dwell calculations are derived from frame Presentation Timestamps (`CAP_PROP_POS_MSEC`), strictly ignoring variable frame rates or arrival clocks.
* **Loop Discontinuity Recovery**: Automatically detects Sentinel feed loop cuts (`pts_ms < last_pts_ms - 2000`) and resets stream tracking state without dropping feeds.
* **Exponential Backoff**: Reconnects with exponential backoff (~2s to 30s) preventing tight-loop network exhaustion.
* **WebRTC WHEP**: Browser previews leverage WHEP protocol for sub-200ms ultra-low latency playback.
