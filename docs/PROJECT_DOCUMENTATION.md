# Sentinel — Full Project Documentation

**Sentinel** is an end-to-end **Automatic Number Plate Recognition (ANPR)** and multi-camera surveillance platform combining a GPU-accelerated **FastAPI + YOLOv8 + ByteTrack + Dual-Engine OCR** backend with a **React 18 + Vite** command dashboard, **PostgreSQL/SQLite** persistence, and **Redis** hot-cache alerting.

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Video Ingestion"]
        CAM["Live Streams (RTSP / WebRTC WHEP / Webcam)"]
        CUSTOM["Project Video Feeds (custom_feeds / MP4)"]
    end

    subgraph Backend["2. Sentinel Backend (FastAPI :8000)"]
        VS["VideoStreamer (Bounded Queue + Frame Decode)"]
        YOLO["YOLOv8 Vehicle + Plate Detection + Class-Agnostic NMS"]
        BT["ByteTrack Tracker (supervision==0.25.0)"]
        GATE["Sweet-Spot Capture & Quality Gate (VoL / FFT)"]
        OCR["Dual OCR (FastPlateOCR CCT-XS + RapidOCR + Optional Cloud LLM)"]
        API["FastAPI REST + MJPEG + SSE / Polling Endpoints"]
    end

    subgraph Storage["3. Data & Cache Layer"]
        REDIS[("Redis 7 (O(1) Watchlist & Hot State)")]
        DB[("PostgreSQL 15 / SQLite (Cameras, Events, Alerts, Routes)")]
        DISK["Local Disk (captured_vehicles/)"]
    end

    subgraph Frontend["4. Command Center UI (Nginx + React :3000)"]
        VW["Live Video Wall & Full-Screen Inspector"]
        GIS["GIS Tracking & Route Map (Leaflet)"]
        THREAT["Active Threats, Watchlist & Vehicle Search"]
        ADMIN["Camera Registry & System Health"]
    end

    CAM & CUSTOM --> VS
    VS --> YOLO
    YOLO --> BT
    BT --> GATE
    GATE -->|"Best Sharp Frame"| OCR
    GATE -->|"Vehicle + 4x Plate Crop"| DISK
    OCR --> API
    API <-->|"O(1) Plate Match"| REDIS
    API <-->|"Async SQLAlchemy"| DB
    API -->|"Nginx /api/* Proxy"| Frontend
```

---

## 2. Repository Structure

```text
.
├── backend/
│   ├── main.py                       # FastAPI application, lifespan, & all REST/streaming routes
│   ├── Dockerfile                    # CUDA-enabled Python 3.11 backend image
│   ├── requirements.txt              # Active Python dependencies
│   ├── db/
│   │   ├── migrations.py             # Schema migration helpers
│   │   └── schema.sql                # SQL schema reference
│   ├── models/
│   │   ├── database.py               # SQLAlchemy ORM models (5 tables)
│   │   └── schemas.py                # Pydantic request/response schemas
│   ├── utils/
│   │   ├── video_streamer.py         # Multi-camera stream worker, NMS, ByteTrack & OCR dispatch
│   │   ├── anpr_tracking.py          # Track lifecycle & sweet-spot capture logic
│   │   ├── anpr_onnx.py              # ONNX Runtime inference wrappers
│   │   ├── anpr_reads.py             # Plate normalization, validation & best-read selection
│   │   ├── anpr_runtime.py           # Bounded queues, thermal/VRAM watchdog & runtime metrics
│   │   ├── database.py               # Async SQLAlchemy engine & session factory
│   │   ├── redis_cache.py            # O(1) Redis watchlist & live cache helpers
│   │   └── sentinel_client.py        # Upstream stream/catalog client
│   ├── scripts/
│   │   └── export_anpr_models.py     # Export YOLOv8 / ANPR models to ONNX
│   └── tests/                        # Backend unit & integration tests
├── frontend/
│   ├── Dockerfile                    # Multi-stage Node 20 build -> Nginx Alpine (:3000)
│   ├── nginx.conf                    # SPA fallback + /api/* reverse proxy to backend:8000
│   ├── package.json                  # React 18, Vite 5, Leaflet, Lucide, hls.js
│   └── src/
│       ├── App.jsx                   # Enterprise sidebar shell, telemetry bar, live threat toast
│       ├── App.css                   # Unified dark command theme & component styles
│       ├── constants/cameras.js      # Default 31-node camera metadata
│       └── components/
│           ├── VideoWall.jsx         # Grid matrix, custom feeds, captures modal & live inspector
│           ├── GISMap.jsx            # Leaflet map, live vehicle markers & route polylines
│           ├── AlertPanel.jsx        # Severity-filtered watchlist hit stream
│           ├── WatchlistManager.jsx  # Add/delete watchlist targets synced with Redis
│           ├── VehicleSearch.jsx     # Plate lookup, stats & transit timeline
│           ├── CameraRegistry.jsx    # Bulk CSV camera onboarding
│           └── SystemHealth.jsx      # Frame-verified health KPIs, CSV exports & status table
├── infra/
│   ├── docker/init.sql               # PostgreSQL initialization SQL
│   └── k8s/                          # Kubernetes backend & DeepStream manifests
├── deepstream/                       # NVIDIA DeepStream config & label files
├── docs/                             # Architecture, HLD, blur-filter & setup guides
├── tests/                            # Standalone ANPR pipeline, ONNX, tracking & scale tests
├── docker-compose.yml                # 4-service stack (postgres, redis, backend, frontend)
├── .env.example                      # Documented environment variable template
├── cameras_catalogue.json            # Camera catalogue metadata
├── LICENSE                           # All Rights Reserved proprietary notice
└── README.md                         # Quickstart & repository overview
```

---

## 3. Computer Vision & ANPR Pipeline

```mermaid
flowchart TD
    A["Decoded Frame (OpenCV / FFmpeg)"] --> B["YOLOv8 Vehicle Detection"]
    B --> C["Class-Agnostic NMS (Removes Overlapping Boxes)"]
    C --> D["ByteTrack Multi-Object Tracker (Stable IDs)"]
    D --> E{"Sweet-Spot Gate & Quality Filter"}
    E -->|"Blurry / Out of Frame"| F["Hold Track & Wait for Sharper Frame"]
    E -->|"Sharp Full-Vehicle Frame"| G["Crop Vehicle + 4x Upscaled Plate"]
    G --> H["OCR Inference (FastPlateOCR + RapidOCR / Cloud LLM)"]
    H --> I["Plate Normalization & Best-Read Selection"]
    I --> J{"Redis O(1) Watchlist Match?"}
    J -->|"Hit"| K["Persist Alert + Dispatch Live HUD Toast"]
    J -->|"Normal"| L["Persist ANPREvent + Update VehicleRoute"]
```

### Pipeline Stages & Modules
1. **Bounded Frame Ingestion (`backend/utils/video_streamer.py`, `anpr_runtime.py`):**
   - Live streams prioritize freshness (drop-oldest policy on bounded queues); local video files support exhaustive processing.
   - Supports per-camera custom video overrides (`custom_feeds/`), single-feed isolation mode, and global pause/resume controls.
2. **Detection & Jitter-Free Tracking (`video_streamer.py`, `anpr_tracking.py`):**
   - **YOLOv8 (`ultralytics`)** detects vehicles (`car`, `motorcycle`, `bus`, `truck`) and license plates.
   - **Class-Agnostic NMS** prevents duplicate overlapping detections for the same physical vehicle.
   - **`supervision.ByteTrack` (`supervision==0.25.0`)** assigns persistent track IDs across frames for both fast and slow vehicles.
3. **Sweet-Spot Capture & Quality Gate (`anpr_reads.py`, `anpr_tracking.py`):**
   - Evaluates bounding-box geometry, margin clearance (ensuring the full vehicle and plate are inside the frame), and **Variance of Laplacian (VoL) / FFT** sharpness before committing a capture to `captured_vehicles/`.
4. **Dual-Engine OCR & 4x Super-Resolution (`anpr_onnx.py`, `anpr_reads.py`):**
   - Upscales cropped plates 4x and runs **FastPlateOCR (CCT-XS ONNX)** and **RapidOCR (PP-OCRv4)** locally, with optional **Cloud Vision LLM** fallback (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`) configured via `.env`.
   - Normalizes plate strings (e.g., Indian HSRP formats) and tracks best-read confidence per track ID.

---

## 4. Database Schema & Caching

Defined in [backend/models/database.py](file:///c:/Hackathon/backend/models/database.py) using Async SQLAlchemy (PostgreSQL in Docker, SQLite fallback locally):

| Table | Key Columns | Purpose |
|---|---|---|
| `cameras` | `id`, `camera_id` (unique), `name`, `latitude`, `longitude`, `rtsp_url`, `hls_url`, `whep_url`, `zone_id`, `status`, `department_owner`, `storage_type`, `last_seen` | Registered camera endpoints and GIS coordinates |
| `watchlist` | `id`, `plate_number` (unique), `severity`, `reason`, `added_by`, `created_at`, `expires_at` | Target plates synced with Redis `O(1)` cache |
| `anpr_events` | `id`, `camera_id`, `plate_number`, `confidence`, `vehicle_type`, `pts_ms`, `detected_at`, `bbox` (JSON) | Verified plate sighting ledger |
| `alerts` | `id`, `event_id`, `plate_number`, `camera_id`, `severity`, `message`, `acknowledged`, `created_at` | Watchlist threat hit history |
| `vehicle_routes` | `id`, `plate_number` (unique), `first_sighting`, `last_sighting`, `sighting_count`, `camera_sequence` (JSON) | Multi-camera transit sequence for GIS route plotting |

---

## 5. REST & Streaming API Reference

Interactive Swagger UI is served at `http://localhost:8000/docs`.

### Cameras, Streams & Live Detection
| Method & Path | Description |
|---|---|
| `GET /api/cameras` | List all registered cameras |
| `POST /api/cameras` | Register a new camera |
| `PATCH /api/cameras/{camera_id}/location` | Update camera coordinates |
| `GET /api/cameras/health` | Live frame-verified stream health per camera |
| `GET /api/cameras/{camera_id}/live` | MJPEG live stream with AI annotations |
| `GET /api/cameras/{camera_id}/raw` | Raw MJPEG stream |
| `GET /api/cameras/{camera_id}/video` | Video stream endpoint (`GET`/`HEAD`) |
| `POST /api/cameras/{camera_id}/whep` | WebRTC WHEP signaling proxy |
| `POST /api/cameras/{camera_id}/detect` | Real-time YOLOv8 detection on submitted frame |
| `POST /api/cameras/{camera_id}/ocr-crop` | High-resolution OCR on cropped plate region |
| `GET /api/cameras/{camera_id}/events` | Recent ANPR sightings for a specific camera |
| `GET /api/anpr/runtime` | Runtime queue, thermal, and worker metrics |

### Custom Feeds, Captures & Feed Controls
| Method & Path | Description |
|---|---|
| `GET /api/custom-feeds` | List available local `.mp4` feeds in `custom_feeds/` |
| `POST /api/custom-feeds/select` | Enable/assign custom video feed(s) |
| `POST /api/custom-feeds/upload` | Upload a custom `.mp4` feed |
| `GET /api/custom-feeds/stream` | Stream a custom feed (`GET`/`HEAD`) |
| `GET /api/captures` | List captured vehicle & plate frames (`source=live\|custom`) |
| `GET /api/captures/image` | Retrieve a captured vehicle or plate JPEG |
| `GET /api/feeds/status` | Global feed running/paused/single-mode state |
| `POST /api/feeds/stop-all` | Immediately stop all live and custom feeds |
| `POST /api/feeds/resume` | Resume all feeds or a specific `camera_id` |
| `POST /api/feeds/pause` | Pause a specific camera feed |
| `POST /api/feeds/single-mode` | Isolate processing to 1 active camera feed |

### Watchlist, Alerts, Tracking & Reports
| Method & Path | Description |
|---|---|
| `GET /api/events` | Recent verified plate detections across the grid |
| `GET /api/vehicle/{plate}` | Full sighting profile & multi-camera coordinates |
| `GET /api/watchlist` | List active watchlist targets |
| `POST /api/watchlist` | Add target plate to DB + Redis cache |
| `DELETE /api/watchlist/{plate}` | Remove target plate |
| `GET /api/alerts` | Server-Sent Events (SSE) alert stream |
| `GET /api/alerts/history` | Recent watchlist hit history |
| `POST /api/registry/bulk-upload` | Bulk onboard cameras via CSV |
| `GET /api/reports/gap-analysis` | Export camera coverage gap analysis CSV |
| `GET /api/reports/detections` | Export historical ANPR detections CSV |
| `GET /api/export` | Export ANPR log CSV |
| `GET /api/health` / `GET /api/health/detailed` | Service & subsystem health diagnostics |
| `GET /api/logs` | Tail recent backend logs |

---

## 6. Frontend Command Center UI

Built with **React 18**, **Vite 5**, **Lucide Icons**, and **Leaflet**, served in production by **Nginx** ([frontend/nginx.conf](file:///c:/Hackathon/frontend/nginx.conf)) on port `3000` (with `/api/*` proxied to `backend:8000` and `client_max_body_size 250M` for video uploads).

| View / Component | File | Responsibilities |
|---|---|---|
| **App Shell** | [App.jsx](file:///c:/Hackathon/frontend/src/App.jsx) | Persistent sidebar navigation, live telemetry bar (`NODES`, `OCR LOGS`, `HITS`, `TIME`), and live threat toast overlay |
| **Live Video Wall** | [VideoWall.jsx](file:///c:/Hackathon/frontend/src/components/VideoWall.jsx) | `2x3` / `2x4` / `3x4` / `All` camera matrix, AI HUD vs Live mode toggle, Single Feed isolation, Stop/Resume All, Custom Project Videos modal, Captured Vehicles browser, and Full-Screen Live Inspector |
| **GIS Tracking** | [GISMap.jsx](file:///c:/Hackathon/frontend/src/components/GISMap.jsx) | Interactive Leaflet map with camera popups (live preview + recent plates), live vehicle markers, and multi-hop route polylines |
| **Active Threats** | [AlertPanel.jsx](file:///c:/Hackathon/frontend/src/components/AlertPanel.jsx) | Real-time alert feed filterable by `ALL`, `CRITICAL`, `HIGH`, `MEDIUM`, `LOW` with one-click map route tracing |
| **Watchlist Manager** | [WatchlistManager.jsx](file:///c:/Hackathon/frontend/src/components/WatchlistManager.jsx) | Add/remove plates with severity and case notes, synced to Redis `O(1)` hot cache |
| **Vehicle Search** | [VehicleSearch.jsx](file:///c:/Hackathon/frontend/src/components/VehicleSearch.jsx) | Plate lookup with live detection quick-chips, sighting metrics, and transit timeline table |
| **Camera Registry** | [CameraRegistry.jsx](file:///c:/Hackathon/frontend/src/components/CameraRegistry.jsx) | Bulk CSV camera onboarding (`camera_id, name, latitude, longitude, rtsp_url, department_owner, storage_type`) |
| **System Health** | [SystemHealth.jsx](file:///c:/Hackathon/frontend/src/components/SystemHealth.jsx) | Live frame-verified KPIs (frames observed within 8s), CSV report downloads, and per-camera stream status table |

---

## 7. Deployment & Configuration

### Docker Compose (Recommended)
[docker-compose.yml](file:///c:/Hackathon/docker-compose.yml) orchestrates 4 containers on a shared Docker network:
1. `sentinel-postgres` (`postgis/postgis:15-3.3`, port `5432`)
2. `sentinel-redis` (`redis:7-alpine`, port `6379`)
3. `sentinel-backend` (CUDA PyTorch + FastAPI, port `8000`, mounts `./custom_feeds` and `./captured_vehicles`)
4. `sentinel-frontend` (Nginx + React bundle, port `3000`, waits for `backend` healthy)

```bash
cp .env.example .env
docker compose up -d --build
```

> **CPU-Only Hosts:** Remove or comment out the `deploy.resources.reservations.devices` NVIDIA GPU block in [docker-compose.yml](file:///c:/Hackathon/docker-compose.yml) if running without an NVIDIA GPU.

### Key Environment Variables (`.env.example`)
- **Database & Cache:** `DATABASE_URL`, `SYNC_DATABASE_URL`, `REDIS_URL`
- **ANPR Engine & Quality Gate:** `ANPR_ENGINE_MODE`, `ANPR_VISION_PROVIDER`, `ANPR_QUALITY_ENABLED`, `ANPR_VOL_THRESHOLD`, `ANPR_FFT_THRESHOLD`, `ANPR_CAPTURE_POLICY`, `ANPR_CUSTOM_CAPTURE_POLICY`
- **Cloud OCR (Optional):** `GEMINI_API_KEY`, `GEMINI_MODEL`, `GROQ_API_KEY`, `GROQ_MODEL`, `OPENAI_API_KEY`, `OPENAI_MODEL`
- **Frontend Build-Time Tuning:** `VITE_ANPR_INSPECTOR_DETECT_INTERVAL_MS`, `VITE_ANPR_CUSTOM_*`, `VITE_ANPR_GRID_*`, `VITE_GROQ_API_KEY`

---

## 8. Testing & Verification

- **Backend Tests (`backend/tests/`):**
  - `test_api.py`, `test_agents.py`, `test_camera_stream_health.py`, `test_capture_plate_metadata.py`, `test_video_pipeline.py`, `verify_e2e.py`
- **ANPR Pipeline & Scale Tests (`tests/`):**
  - `test_anpr_onnx.py`, `test_anpr_pipeline.py`, `test_anpr_reads.py`, `test_anpr_runtime.py`, `test_anpr_tracking.py`, `simulate_80k_edge_nodes.py`
- **Frontend Production Build:**
  ```bash
  cd frontend && npm run build
  ```
