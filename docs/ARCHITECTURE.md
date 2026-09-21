# 🛰️ Sentinel ANPR — System Architecture

An enterprise-grade, high-throughput surveillance and threat-alerting platform integrating the **Sentinel Camera Grid**, **Apache Kafka**, **LangGraph Multi-Agent Intelligence**, **PostgreSQL + PostGIS**, and a **React 18 Leaflet GIS Dashboard**.

---

## 🏛️ 6-Layer System Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│  LAYER 1: Video Ingestion & Sentinel Camera Grid Integrator            │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ Sentinel Grid Endpoints (RTSP over TCP, HLS, WebRTC WHEP)        │  │
│  │ • Forced TCP: OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"  │  │
│  │ • Monotonic PTS extraction: cap.get(cv2.CAP_PROP_POS_MSEC)       │  │
│  │ • Reconnect backoff: ~2s exponential up to 30s cap               │  │
│  │ • Loop cut / scene discontinuity recovery                         │  │
│  │ • NVIDIA DeepStream 7.x (GPU) OR OpenCV + PaddleOCR (CPU/GPU)    │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ ANPR Events (plate, bbox, pts_ms, conf)
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│  LAYER 2: Event Streaming                                              │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ Apache Kafka Event Broker                                        │  │
│  │ • Topic: anpr-events (partitioned by zone/camera)                │  │
│  │ • In-memory buffered queue fallback for offline/isolated mode    │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Event stream dispatch
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│  LAYER 3: Intelligent Agentic Processing                               │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ LangGraph 5-Agent Supervisor State Machine                       │  │
│  │ 1. PlateExtraction: OCR cleaning, format rules (MH01AB1234)      │  │
│  │ 2. WatchlistMatching: Redis O(1) hot-cache SISMEMBER lookup       │  │
│  │ 3. VehicleClassification: Normalize car/truck/bus/motorcycle/van │  │
│  │ 4. RouteBuilding: Multi-camera transit trajectory calculation    │  │
│  │ 5. AlertGeneration: Multi-factor threat scoring & SSE dispatch   │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
           ┌────────────────────────┼────────────────────────┐
           ▼                        ▼                        ▼
┌──────────────────────┐ ┌────────────────────┐ ┌─────────────────────────┐
│ PostgreSQL (PostGIS) │ │ Redis Hot Cache    │ │ Elasticsearch (Optional)│
│ • Cameras            │ │ • Watchlist set    │ │ • Search & aggregates   │
│ • Sighting Events    │ │ • O(1) hit checks  │ │ • Plate history         │
│ • Geospatial Routes  │ │ • Sub-millisecond  │ │                         │
└──────────┬───────────┘ └────────────────────┘ └─────────────────────────┘
           │
           ▼
┌────────────────────────────────────────────────────────────────────────┐
│  LAYER 5: FastAPI REST Backend & Live Push Engine                      │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ • /api/cameras: Camera registry & dynamic catalog sync           │  │
│  │ • /api/ingest: Detection ingestion from DeepStream / workers     │  │
│  │ • /api/alerts: Server-Sent Events (SSE) live push stream         │  │
│  │ • /api/vehicle/{plate}: GeoJSON route coordinates & timeline     │  │
│  │ • /api/watchlist: Hot watchlist management                      │  │
│  │ • /api/export: Criterion 01 compliant ANPR CSV export            │  │
│  │ • /api/health: End-to-end component diagnostics                  │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ REST APIs & Live SSE Push
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│  LAYER 6: Tactical Command Center Dashboard (React 18 + Leaflet GIS)   │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ • GIS Map: OpenStreetMap tiles, camera markers, route polylines  │  │
│  │ • Video Wall: WebRTC WHEP (<200ms) & HLS multi-stream view       │  │
│  │ • Threat Alert Panel: Color-coded severity stream with route link│  │
│  │ • Vehicle Search: Plate lookup with transit timeline table       │  │
│  │ • Watchlist Manager: Instant hot-cache registration              │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Technology Stack Justification

| Layer | Technology | Engineering Rationale |
|---|---|---|
| **Video Capture** | NVIDIA DeepStream 7.x & OpenCV | Batched RTSP decoding, GStreamer hardware acceleration, forced TCP transport (`rtsp_transport;tcp`), fallback pure-Python support. |
| **Plate Detection** | YOLOv9s | High mAP on license plates, optimized for real-time edge and server inference. |
| **OCR Recognition** | PaddleOCR v5 | 98.42% accuracy on Indian dual-row plates, contrast-adaptive pre-processing. |
| **Timing Engine** | Monotonic PTS (`CAP_PROP_POS_MSEC`) | Never relies on system arrival time or variable `CAP_PROP_FPS`; handles GOP buffer replays accurately. |
| **Event Streaming** | Apache Kafka | Decouples video capture from processing; partitions by camera zone to guarantee chronological ordering. |
| **Agent Orchestration** | LangGraph 1.0 | 5-agent supervisor state graph with conditional edges, structured state schemas, and deterministic fallback. |
| **Hot Watchlist** | Redis 7.x Sets | $O(1)$ `SISMEMBER` queries (<1ms) allowing continuous checks against 100,000+ plates without database bottlenecks. |
| **Spatial Database** | PostgreSQL 15 + PostGIS | Native `POINT` and `LINESTRING` geometry storage for multi-camera route reconstruction. |
| **Application Server** | FastAPI (Async Python 3.11) | High concurrency with asyncpg and native Server-Sent Events (SSE) for zero-latency dashboard alerts. |
| **Web Dashboard** | React 18 + Leaflet + Vite | Tactical dark theme, zero-API-key OpenStreetMap tiles, low-latency WHEP player integration. |

---

## 🔄 End-to-End Data Flow

1. **Ingestion**:
   - Sentinel camera streams (RTSP over TCP or HLS) are ingested by the video worker.
   - Frames are decoded, and monotonic Presentation Timestamps (PTS) are extracted.
2. **Detection & OCR**:
   - YOLOv9 detects the plate bounding box.
   - Plate ROI is rectified, contrast-enhanced, and fed to PaddleOCR.
   - Raw plate string is cleaned (e.g. `0J-05 cd 1234` $\to$ `GJ05CD1234`).
3. **Event Ingestion & Buffering**:
   - Worker posts detection to `/api/ingest`.
   - Event is stored in `anpr_events` and published to Kafka topic `anpr-events`.
4. **LangGraph Agent Workflow**:
   - `PlateExtraction`: Validates format against Indian vehicle registration standards.
   - `WatchlistMatching`: Checks Redis hot cache in $O(1)$.
   - `VehicleClassification`: Normalizes vehicle category (`car`, `truck`, `bus`, `motorcycle`, `van`).
   - `RouteBuilding`: Appends coordinate sighting to the vehicle route history.
   - `AlertGeneration`: Computes composite threat score. If watchlisted, generates `HIGH` alert; if sightings $\ge 3$, escalates to `CRITICAL`.
5. **Real-Time Push**:
   - Alert record is written to `alerts` table and pushed to `alert_queue`.
   - EventSource SSE pushes the alert JSON immediately to the frontend dashboard.
6. **Command Center Visualization**:
   - Alert card illuminates in AlertPanel with sound indicator.
   - Operator clicks "Trace Route on Map", transitioning to GISMap where the blue polyline and camera hop markers render instantly.

---

## 📈 Path to 80,000 Cameras

| Scale | Architecture | Deployment Target |
|---|---|---|
| **PoC (5-20 cameras)** | Single node / Docker Compose | Local workstation or cloud VM |
| **Municipal (100-500 cameras)** | Kubernetes cluster with DeepStream DaemonSets, 3-node Kafka cluster, replicated PostgreSQL with PostGIS | City command center / District HQ |
| **National (80,000+ cameras)** | **Federated Edge Computing**: Jetson Orin units at local police stations run DeepStream locally. Only 100-byte metadata events are transmitted over 4G/WAN to central Kafka. Reduces bandwidth by **7500x** (from 1.5 MB/s to 0.2 KB/s per camera). | State & National Datacenters |
