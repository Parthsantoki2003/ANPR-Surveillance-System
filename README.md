# Sentinel — AI ANPR & Multi-Camera Surveillance System

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%2018%20%2B%20Vite-61DAFB?logo=react)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)](https://www.docker.com/)

---

## Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation & Docker Setup](#installation--docker-setup)
  - [Local Development (Without Docker)](#local-development-without-docker)
- [Command Center UI](#command-center-ui)
- [API Reference](#api-reference)
- [Documentation](#documentation)
- [License](#license)
- [Contact & Acknowledgements](#contact--acknowledgements)

---

## Overview
**Sentinel** is a real-time **Automatic Number Plate Recognition (ANPR)** and multi-camera surveillance platform powered by **YOLOv8**, **ByteTrack**, **4x Plate Super-Resolution**, and **Dual-Engine OCR** (Cloud Vision LLMs + offline edge OCR). It pairs a high-throughput GPU inference backend (**FastAPI**, **PostGIS**, **Redis**) with a modern **React** command dashboard featuring a live multi-camera video wall, full-screen ANPR inspector, GIS route reconstruction, and real-time watchlist threat alerts.

---

## Key Features
| Feature | Description |
|---|---|
| **Multi-Source Video Ingestion** | Supports live RTSP/WebRTC/MJPEG streams as well as local project video feeds (`custom_feeds/`) with automatic reconnection and per-camera feed controls. |
| **YOLOv8 + ByteTrack + Class-Agnostic NMS** | Jitter-free multi-object vehicle tracking using `supervision.ByteTrack` (`supervision==0.25.0`), class-agnostic NMS to eliminate duplicate boxes, and smooth bounding-box rendering. |
| **Sweet-Spot Capture & Quality Gate** | Tracks each vehicle through an optimal capture zone, scores frame sharpness (Laplacian variance), and selects the clearest full-vehicle + plate frame before triggering OCR. |
| **Dual-Engine OCR & 4x Super-Resolution** | Upscales cropped plates 4x and runs **Cloud Vision LLMs** (Gemini / OpenAI / Groq) or fast offline OCR (**FastPlateOCR / EasyOCR**), reducing redundant cloud calls. |
| **O(1) Redis Watchlist & Threat Alerts** | Instant plate matching against an in-memory Redis watchlist with severity tiers (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), deduplication, and live HUD toast notifications. |
| **GIS Trajectory Reconstruction** | Interactive **Leaflet** map plotting camera nodes, live vehicle detections, and multi-hop route reconstruction across cameras. |
| **Containerized 4-Service Stack** | One-command deployment via `docker-compose.yml` (`sentinel-postgres`, `sentinel-redis`, `sentinel-backend`, `sentinel-frontend`). |

---

## Architecture

### 1. System & Service Topology
```mermaid
flowchart TD
    subgraph Sources["Video & Feed Sources"]
        direction TB
        CAM["Live Camera Streams (RTSP / WebRTC / Webcam)"]
        VID["Project Video Feeds (custom_feeds / MP4)"]
    end

    subgraph Backend["Sentinel Backend (FastAPI + GPU AI Pipeline)"]
        direction TB
        ING["Video Streamer & Bounded Frame Queue"]
        TRK["YOLOv8 + Class-Agnostic NMS + ByteTrack"]
        GATE["Sweet-Spot Capture & Laplacian Quality Gate"]
        OCR["4x Plate Upscale + Cloud LLM / Edge OCR"]
        API["FastAPI REST + MJPEG + Alert Dispatch"]
    end

    subgraph Data["Data & Cache Layer"]
        direction LR
        REDIS[("Redis 7 (O(1) Watchlist & Hot State)")]
        PG[("PostgreSQL 15 + PostGIS (Events, Cameras, Alerts)")]
    end

    subgraph Frontend["Command Center UI (Nginx + React 18)"]
        direction TB
        UI_VW["Live Video Wall & Full-Screen Inspector"]
        UI_GIS["GIS Tracking & Route Reconstruction"]
        UI_TH["Active Threats, Watchlist & Vehicle Search"]
    end

    CAM & VID --> ING
    ING --> TRK
    TRK --> GATE
    GATE -->|"Best Sharp Frame"| OCR
    OCR -->|"Verified Plate & Crop"| API
    API <-->|"Sub-millisecond Match"| REDIS
    API <-->|"Persist Detections & Routes"| PG
    API -->|"HTTP /api Proxy (Port 3000 -> 8000)"| Frontend
```

### 2. Real-Time ANPR & Tracking Pipeline
```mermaid
flowchart TD
    F["Decoded Video Frame"] --> DET["YOLOv8 Vehicle Detection"]
    DET --> NMS["Class-Agnostic NMS (No Duplicate Boxes)"]
    NMS --> BT["ByteTrack Multi-Object Tracker (Stable Track IDs)"]
    BT --> SS{"Sweet-Spot Gate & Sharpness Check"}
    SS -->|"Blurry / Out of Zone"| SKIP["Wait for Better Frame in Track"]
    SS -->|"Sharp Full-Vehicle Frame"| CROP["Save Vehicle Crop + 4x Plate Crop"]
    CROP --> OCR["OCR Engine (Cloud Vision LLM / FastPlateOCR)"]
    OCR --> WL{"Redis Watchlist Match?"}
    WL -->|"Match Found"| ALERT["Trigger Threat Alert + Live HUD Toast"]
    WL -->|"Normal Vehicle"| LOG["Store Sighting in PostGIS + Update UI Strip"]
```

---

## Getting Started

### Prerequisites
- **Docker & Docker Compose** (recommended for full-stack deployment)
- **NVIDIA GPU + NVIDIA Container Toolkit** (for CUDA acceleration in `sentinel-backend`; on CPU-only machines, remove the `deploy.resources.reservations` GPU block in `docker-compose.yml`)
- For local non-Docker dev: **Python 3.11+**, **Node.js 20+**, **PostgreSQL (PostGIS)**, and **Redis**

### Installation & Docker Setup
1. **Clone the repository:**
   ```bash
   git clone https://github.com/Parthsantoki2003/ANPR-Surveillance-System.git
   cd ANPR-Surveillance-System
   ```

2. **Create environment configuration:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to add optional API keys (e.g., `GEMINI_API_KEY`, `GROQ_API_KEY`) or custom stream settings.

3. **Build and start all 4 services (`postgres`, `redis`, `backend`, `frontend`):**
   ```bash
   docker compose up -d --build
   ```

4. **Access the application:**
   - **Command Center UI:** `http://localhost:3000`
   - **Backend API & Swagger Docs:** `http://localhost:8000/docs`

### Local Development (Without Docker)
```bash
# 1. Start PostgreSQL & Redis (or use Docker for just DBs)
docker compose up -d postgres redis

# 2. Backend (FastAPI)
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate
pip install -r backend/requirements.txt
cd backend && uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 3. Frontend (React + Vite)
cd frontend
npm install
npm run dev
```

---

## Command Center UI
- **Video Wall:** Multi-camera grid (`2x3`, `2x4`, `3x4`, `All`), Single Feed mode, Custom Project Video launcher, Captured Vehicles browser, and Full-Screen Live Inspector with real-time ANPR plate cards.
- **GIS Tracking:** Interactive Leaflet map with camera markers, live detection pins, and multi-camera route reconstruction.
- **Active Threats:** Real-time watchlist hit stream filtered by severity (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) with one-click route tracing.
- **Watchlist Manager:** Add/remove target plates synced with Redis `O(1)` hot cache.
- **Vehicle Search:** Query any plate to view sighting count, coordinates, and transit timeline.
- **Camera Registry:** Bulk CSV onboarding for dispersed cameras.
- **System Health:** Live frame-verified camera status, gap analysis CSV export, and detection report export.

---

## API Reference
Interactive OpenAPI documentation is available at `http://localhost:8000/docs`. Key endpoints include:
- **Cameras & Feeds:** `GET /api/cameras`, `GET /api/cameras/health`, `GET /api/feeds/status`, `POST /api/registry/bulk-upload`
- **Detections & Vehicles:** `GET /api/events`, `GET /api/vehicle/{plate}`, `GET /api/captures`
- **Watchlist & Alerts:** `GET /api/watchlist`, `POST /api/watchlist`, `DELETE /api/watchlist/{plate}`, `GET /api/alerts/history`
- **Reports:** `GET /api/reports/gap-analysis`, `GET /api/reports/detections`

---

## Documentation
- [**Full Project Documentation**](docs/PROJECT_DOCUMENTATION.md) — Complete system architecture, database schema, API reference, ANPR pipeline, UI guide, and deployment reference
- [High-Level Design (HLD)](docs/HLD_Architecture.md)
- [ANPR Pipeline Architecture](docs/anpr/ARCHITECTURE.md)
- [Blur Filter & Quality Gate Guide](docs/anpr/BLUR_FILTER_GUIDE.md)
- [ANPR Pipeline Setup Reference](docs/anpr/PIPELINE_SETUP.md)

---

## License
Copyright (c) 2026 Parth Santoki. **All Rights Reserved.**  
This repository and its source code are proprietary. Unauthorized copying, modification, distribution, or commercial use is prohibited without prior written permission. See [LICENSE](LICENSE) for full terms.

---

## Contact & Acknowledgements
- **Lead Engineer:** Parth Santoki (`parthsantoki5834@gmail.com`)
- **Built With:** FastAPI, React, Vite, YOLOv8, Supervision (ByteTrack), OpenCV, FastPlateOCR, PostGIS, Redis, and Docker.

