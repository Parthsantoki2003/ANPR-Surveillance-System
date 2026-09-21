# 🛰️ Sentinel ANPR & Real-Time Tracking Grid

[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.2+-61DAFB?logo=react)](https://react.dev)
[![Leaflet](https://img.shields.io/badge/Leaflet-1.9+-199900?logo=leaflet)](https://leafletjs.com)
[![PostGIS](https://img.shields.io/badge/PostGIS-15--3.3-336791?logo=postgresql)](https://postgis.net)
[![Redis](https://img.shields.io/badge/Redis-7.x-DC382D?logo=redis)](https://redis.io)
[![Kafka](https://img.shields.io/badge/Kafka-7.5-231F20?logo=apachekafka)](https://kafka.apache.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0-FF6F00)](https://langchain-ai.github.io/langgraph/)

An enterprise-grade, high-throughput Automatic Number Plate Recognition (ANPR), route reconstruction, and threat alerting platform tailored for the **Sentinel Camera Grid**.

---

## 🏛️ System Architecture

```
Sentinel Grid (RTSP over TCP / HLS) ──> OpenCV/DeepStream Video Worker (Monotonic PTS)
                                                  │
                                                  ▼
                                       Kafka Stream ('anpr-events')
                                                  │
                                                  ▼
                                      LangGraph Multi-Agent Supervisor
                         ┌────────────────────────┼────────────────────────┐
                         ▼                        ▼                        ▼
               Plate Normalization       Redis O(1) Watchlist       PostGIS Route Builder
                         │                        │                        │
                         └────────────────────────┼────────────────────────┘
                                                  ▼
                                      Alert Generation & Severity
                                                  │
                                                  ▼
                                        FastAPI Core & SSE
                                                  │
                                                  ▼
                                     React + Leaflet GIS Dashboard
```

---

## 📁 Project Directory Structure

```
sentinel-hackathon/
├── backend/                  # FastAPI Application & AI Agents
│   ├── db/                   # Database schemas & migrations
│   ├── models/               # SQLAlchemy ORM & Pydantic schemas
│   ├── utils/                # Database, Redis, Kafka & Sentinel client utils
│   ├── workers/              # Video capture daemon & stream simulator
│   ├── tests/                # Automated pytest & e2e verification suite
│   ├── Dockerfile            # Container configuration
│   └── requirements.txt      # Python dependencies
├── frontend/                 # React 18 GIS Dashboard
│   ├── public/               # Static assets & HTML template
│   ├── src/
│   │   ├── components/       # GISMap, VideoWall, AlertPanel, WatchlistManager
│   │   ├── hooks/            # Custom React hooks (SSE, fetch)
│   │   └── App.jsx           # Main application interface
│   ├── Dockerfile            # Container configuration
│   └── package.json          # Node dependencies
├── deepstream/               # NVIDIA DeepStream pipeline configurations & models
├── infra/                    # Docker, Kubernetes & Grafana manifests
│   └── docker/init.sql       # PostGIS initialization script
├── docs/                     # Technical documentation & Hackathon evaluation mapping
├── .env.example              # Environment template
├── docker-compose.yml        # Multi-container orchestration
└── README.md                 # Project guide
```

---

## 🚀 Quick Start

### 1. Boot Services via Docker Compose
```bash
docker-compose up -d
```

### 2. Verify Health
```bash
curl http://localhost:8000/api/health
```

### 3. Open Web Dashboard
Navigate to `http://localhost:3000` to interact with the live GIS Map, Video Wall, and Alert feeds.
