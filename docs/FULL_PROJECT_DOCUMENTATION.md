# 🛰️ Sentinel ANPR & Multi-Camera Vehicle Tracking Grid (v2.5) — Comprehensive Project Documentation

An enterprise-grade, high-throughput Automatic Number Plate Recognition (ANPR), multi-camera route reconstruction, and real-time threat-alerting platform integrating the **Sentinel Camera Grid**, **MediaMTX WebRTC (WHEP) Gateway**, **Apache Kafka**, **PostgreSQL + PostGIS**, **Redis**, **LangGraph Multi-Agent Orchestration**, and a **React 18 Leaflet GIS Command Center**.

---

## 📋 Table of Contents

1. [Executive Overview & System Objectives](#1-executive-overview--system-objectives)
2. [High-Level & 6-Layer Architecture](#2-high-level--6-layer-architecture)
3. [Technology Stack & Architectural Rationale](#3-technology-stack--architectural-rationale)
4. [Zero-Lag Live Video Streaming & WebRTC (WHEP) Architecture](#4-zero-lag-live-video-streaming--webrtc-whep-architecture)
5. [AI Detection, Perspective-Depth Classifier & High-Sensitivity ANPR Engine](#5-ai-detection-perspective-depth-classifier--high-sensitivity-anpr-engine)
6. [LangGraph 5-Agent Supervisor State Machine](#6-langgraph-5-agent-supervisor-state-machine)
7. [Database Schemas & Data Storage Architecture](#7-database-schemas--data-storage-architecture)
8. [REST & Streaming API Reference](#8-rest--streaming-api-reference)
9. [Frontend Command Center & Tactical Video Wall Inspector](#9-frontend-command-center--tactical-video-wall-inspector)
10. [Sentinel Camera Grid & Stream Ingestion Protocol](#10-sentinel-camera-grid--stream-ingestion-protocol)
11. [Grid Transit Simulator & Test Harness](#11-grid-transit-simulator--test-harness)
12. [Deployment, Infrastructure & Edge Scaling (80k Cameras)](#12-deployment-infrastructure--edge-scaling-80k-cameras)
13. [Automated Verification & Hackathon Criteria Mapping](#13-automated-verification--hackathon-criteria-mapping)
14. [Developer Installation, Operations & Troubleshooting](#14-developer-installation-operations--troubleshooting)

---

## 1. Executive Overview & System Objectives

The **Sentinel ANPR Platform** is an intelligent video surveillance and vehicle tracking grid designed to solve critical public safety, law enforcement, and municipal traffic management challenges across geographically dispersed regions (spanning over 1,000 km across Gujarat).

Traditional ANPR systems suffer from severe architectural limitations:
* **High CPU decoding overhead**: Synchronous RTSP-to-MJPEG transcoders choke server CPUs and saturate browser HTTP connection pools.
* **Jittery detection overlays**: Low inference frame rates cause bounding boxes to jump erratically across the screen.
* **Missed distant vehicles**: Rigid pixel-size filters and high confidence thresholds drop small or incoming vehicles.
* **Optical character confusion**: Dual-row Indian plates, dark shadows, and stylized fonts frequently cause OCR misreads.

**Sentinel v2.5** addresses these challenges with breakthrough optimizations:
* **Hardware-Accelerated WebRTC (WHEP)**: Client GPU decodes H.264 video at native 30–60 FPS with sub-200ms latency, bypassing server CPU transcoding completely.
* **60 FPS HUD with Smooth Canvas Interpolation**: Decouples 150ms neural inference from 60 FPS canvas animation via linear lerp interpolation (`x += (tx - x) * 0.35`).
* **Perspective-Depth Vehicle Body Style Classification**: Normalizes bounding box dimensions by vertical horizon depth scale to accurately differentiate `SUV / CROSSOVER`, `SEDAN`, `HATCHBACK`, `AUTO-RICKSHAW`, `MOTORCYCLE`, `COMMERCIAL TRUCK`, and `BUS`.
* **High-Sensitivity Downscaled Plate Detection**: Lowered thresholds (`ref_vw >= 72`, `ref_vh >= 46`, plate detector `conf=0.22`, OCR `conf=0.35`) and an accelerated 0.75s background thread submission capture distant and fast-moving vehicles.
* **Full Camera Inspector & ANPR Side Panel**: Click-to-inspect interactive workspace featuring live feeds, active vehicle counts, real-time passing logs with vehicle category badges, and 1-click GIS trajectory tracing.
* **LangGraph 5-Agent Intelligence**: Multi-agent graph state machine (Plate Extraction, Watchlist Matching, Vehicle Classification, Route Reconstruction, Alert Generation) replaces static `if-else` rules.
* **Sub-Millisecond $O(1)$ Hot Watchlist**: Redis set operations flag watchlisted vehicles in $<1\text{ ms}$.

---

## 2. High-Level & 6-Layer Architecture

```mermaid
flowchart TD
    subgraph Layer1["Layer 1: Video Ingestion & Streaming Gateway"]
        L1A["Sentinel Camera Grid (RTSP over TCP, HLS, WebRTC WHEP)"]
        L1B["MediaMTX Gateway (:8889 WebRTC, :8554 RTSP)"]
        L1C["Monotonic PTS Engine (CAP_PROP_POS_MSEC)"]
        L1A --> L1B --> L1C
    end

    subgraph Layer2["Layer 2: Event Streaming & Message Broker"]
        L2A["Apache Kafka Event Broker ('anpr-events')"]
    end

    subgraph Layer3["Layer 3: LangGraph 5-Agent Supervisor"]
        L3A["1. PlateExtraction Agent"]
        L3B["2. WatchlistMatching Agent"]
        L3C["3. VehicleClassification Agent"]
        L3D["4. RouteBuilding Agent"]
        L3E["5. AlertGeneration Agent"]
        L3A --> L3B --> L3C --> L3D --> L3E
    end

    subgraph Layer4["Layer 4: Storage & Caching Layer"]
        L4A[("PostgreSQL 15 + PostGIS")]
        L4B[("Redis 7.x Hot Watchlist O(1) Cache")]
        L4C[("SQLite Automatic Fallback DB")]
    end

    subgraph Layer5["Layer 5: FastAPI REST Backend & Live Push"]
        L5A["FastAPI REST Endpoints (/api/cameras, /api/vehicle, /api/export)"]
        L5B["WHEP Proxy & Real-Time Frame Inference (/api/cameras/{id}/detect)"]
        L5C["Server-Sent Events (SSE) Live Alert Stream (/api/alerts)"]
    end

    subgraph Layer6["Layer 6: Tactical Command Center GIS Dashboard"]
        L6A["React 18 Video Wall with 60 FPS Canvas HUD & ANPR Side Panel"]
        L6B["Interactive Leaflet GIS Map with Live Radar Beacon & Trajectory Polylines"]
        L6C["Threat Alert Console & Hot Watchlist Manager"]
    end

    Layer1 -->|"Direct WHEP RTP Video (Hardware Decoded)"| Layer6
    Layer6 -->|"Sampled 640x360 JPEG (150ms)"| Layer5
    Layer5 -->|"YOLOv8 + EasyOCR Inference"| Layer3
    Layer3 --> Layer4
    Layer3 --> Layer2
    Layer5 --> Layer6
```

---

## 3. Technology Stack & Architectural Rationale

| Domain | Technology Selected | Rationale & Advantage |
|---|---|---|
| **Live Video Streaming** | MediaMTX + WebRTC WHEP (`:8889`) | Browser-native hardware-accelerated H.264 decoding (<200ms latency) without server CPU transcoding bottlenecks. |
| **Object Detection** | Ultralytics YOLOv8n (CUDA) | 640p inference in ~14ms per frame, per-class confidence gating, and two-wheeler rider box fusion. |
| **License Plate Detection** | Custom YOLOv8 Plate Detector (`license_plate_detector.pt`) | High-sensitivity localization (`conf=0.22`) down to 16x6 px crops with lower bumper fallback. |
| **OCR Character Recognition** | EasyOCR (CUDA) + Bicubic CLAHE Filter | Neural text recognition with Indian RTO regex validation and character disambiguation tables. |
| **Event Streaming** | Apache Kafka (Confluent 7.5) | Zone-partitioned event log guaranteeing sequential chronological ordering across statewide feeds. |
| **Agent Orchestration** | LangGraph 1.0 (LangChain) | Directed graph state machine supporting isolated agent nodes, conditional edge routing, and LLM fallback. |
| **Caching Layer** | Redis 7.x | Sub-millisecond $O(1)$ set lookups (`SISMEMBER`) enabling continuous target verification without database load. |
| **Primary Database** | PostgreSQL 15 + PostGIS 3.3 | Enterprise spatial database with native `GEOMETRY(Point, 4326)` and `GEOMETRY(LineString, 4326)` indexing. |
| **Local Fallback DB** | SQLite + Aiosqlite | Zero-configuration automatic failover when PostgreSQL container is unavailable in local dev or edge mode. |
| **Application Server** | FastAPI (Async Python 3.11) | Async REST framework with background thread pools, SSE live streaming, and WHEP signaling proxy. |
| **Frontend UI** | React 18 + Vite + Leaflet | Component-based tactical dark interface, 60 FPS requestAnimationFrame canvas HUD, and dynamic GIS polylines. |

---

## 4. Zero-Lag Live Video Streaming & WebRTC (WHEP) Architecture

### 4.1 Traditional Bottlenecks vs. Sentinel's Solution

In conventional surveillance systems, the backend decodes RTSP on CPU via OpenCV, runs AI synchronously, re-encodes as MJPEG, and streams `multipart/x-mixed-replace` over HTTP. When streaming multiple 1080p feeds, this triggers:
1. **CPU Decoding Stalls**: High CPU utilization causes frame drops and macroblock tearing.
2. **Python GIL Starvation**: PyTorch/OCR tasks compete with frame decoding threads.
3. **HTTP/1.1 Connection Exhaustion**: Browsers throttle beyond 6 concurrent image streams.

**Sentinel v2.5** completely decouples live video streaming from AI inference:

```mermaid
sequenceDiagram
    autonumber
    actor Operator as Control Room Operator
    participant Player as RealTimeAICanvasPlayer (<video> + <canvas>)
    participant FastAPI as FastAPI Gateway (:8000)
    participant MediaMTX as MediaMTX Gateway (:8889)
    participant CUDA as YOLOv8 + EasyOCR (CUDA:0)

    Operator->>Player: Opens Video Wall or Clicks Camera
    Player->>Player: new RTCPeerConnection() + createOffer()
    Player->>FastAPI: POST /api/cameras/{id}/whep (application/sdp)
    FastAPI->>MediaMTX: POST /stream/{id}/whep (Basic Auth)
    MediaMTX-->>FastAPI: 201 Created (SDP Answer)
    FastAPI-->>Player: 201 Created (SDP Answer)
    MediaMTX==>>Player: Live H.264 Video over WebRTC UDP (Native 30–60 FPS)

    loop Every 150ms (Asynchronous Frame Sampling)
        Player->>FastAPI: POST /api/cameras/{id}/detect (640x360 JPEG)
        FastAPI->>CUDA: detect_vehicles_on_frame_bytes(id, jpeg)
        CUDA-->>FastAPI: Normalized Detections [{x1, y1, x2, y2, style, conf, plate_text}]
        FastAPI-->>Player: JSON Response (~14ms Inference Time)
    end

    loop Every 16.6ms (60 FPS requestAnimationFrame)
        Player->>Player: Lerp Interpolate Coordinates: pos += (target - pos) * 0.35
        Player->>Operator: Render Tactical HUD Brackets + [STYLE CONF%] + Verified Plate
    end
```

### 4.2 Selective Detection Pausing (`pauseDetection`)
When viewing multiple cameras in the Surveillance Matrix, clicking any camera opens the **High-Definition Camera Inspector**. To prevent browser lag and preserve server GPU capacity, background grid cameras automatically pause their inference loops (`pauseDetection=true`), allocating maximum compute to the inspected camera while maintaining smooth video playback.

---

## 5. AI Detection, Perspective-Depth Classifier & High-Sensitivity ANPR Engine

### 5.1 Multi-Stage Computer Vision Pipeline

```mermaid
flowchart LR
    FRAME["640x360 JPEG Frame\n(WebRTC <video>)"] --> YOLO["Stage 1: YOLOv8n (CUDA)\nimgsz=640, agnostic_nms=True\nPer-Class Confidence Gating"]
    YOLO --> FUSION["Stage 2: Two-Wheeler Fusion\nMerges Person (cls 0) +\nMotorcycle (cls 3)"]
    FUSION --> PERSP["Stage 3: Perspective-Depth\nBody Style Classifier\ndepth_scale = (y2/H)^0.85"]
    PERSP --> HUD["60 FPS Canvas HUD\n[SUV / CROSSOVER 92%]\n[MOTORCYCLE 88%]"]
    PERSP -.->|"Vehicle Crop\n(ref_vw>=72, ref_vh>=46)"| PLATE_YOLO["Stage 4: YOLOv8 Plate Detector\n(conf=0.22, min 16x6 px)"]
    PLATE_YOLO --> ENHANCE["Stage 5: Image Enhancement\nBicubic Upscale + CLAHE\n+ Bilateral Filter"]
    ENHANCE --> EASYOCR["Stage 6: EasyOCR (CUDA)\n+ Position-Specific RTO\nAmbiguity Sanitizer"]
    EASYOCR -->|"Verified Plate (e.g. GJ05ST9999)"| EVENT["Record Sighting +\nWatchlist Check +\nLive Threat Alert"]
```

### 5.2 Perspective-Depth Vehicle Body Style Classification
Because a distant full-size SUV near the horizon appears smaller in pixels than a close compact hatchback near the camera, standard aspect-ratio filters fail. Sentinel computes vertical horizon depth scaling:

$$\text{depth\_scale} = \left(\max\left(0.38, \min\left(1.0, \frac{y_2}{H}\right)\right)\right)^{0.85}$$

$$\text{norm\_w} = \frac{w_{\text{box}} / W}{\text{depth\_scale}}, \quad \text{norm\_h} = \frac{h_{\text{box}} / H}{\text{depth\_scale}}, \quad \text{aspect} = \frac{w_{\text{box}}}{h_{\text{box}}}$$

* **`MOTORCYCLE`**: Fuses overlapping rider (`person`, cls 0) and bike (`motorcycle`, cls 3) bounding boxes, identifying head-on carriageway riders (`0.24 <= cx/W <= 0.84`, `y2/H >= 0.34`, `0.34 <= aspect <= 0.88`).
* **`AUTO-RICKSHAW`**: Identified by compact upright three-wheeler geometry ($0.72 \le \text{aspect} \le 1.06$ and $\text{norm\_w} < 0.145$).
* **`SUV / CROSSOVER`**: High perspective-normalized roof profile ($\text{norm\_h} \ge 0.152$ or $\text{norm\_area} \ge 0.021$).
* **`SEDAN`**: Elongated horizontal profile ($\text{aspect} \ge 1.34$ or $\text{norm\_w} \ge 0.162$).
* **`HATCHBACK`**: Compact passenger vehicle geometry.
* **Commercial Transport**: Categorized as `PICKUP / LCV`, `COMMERCIAL TRUCK`, `HEAVY TRUCK`, `MINIBUS / COACH`, or `TRANSIT BUS` with high-confidence gating (`conf >= 0.42`) to reject roadside noise.

### 5.3 High-Sensitivity Downscaled ANPR Engine
In version 2.5, the license plate detection and OCR pipeline was significantly enhanced:
1. **Lower Thresholds for Far/Incoming Vehicles**:
   - Minimum vehicle crop requirement reduced to `ref_vw >= 72` and `ref_vh >= 46` (previously 105x70).
   - Minimum pixel dimension reduced to `34x22` px (previously 40x28).
2. **Dual-Zone Plate Localization**:
   - Primary: YOLOv8 plate detector with sensitive confidence gating (`conf=0.22`, previously 0.28) detecting plates down to `16x6` px.
   - Secondary Fallback: Automatically crops the lower 60% vehicle bumper region (`by1=ch*0.40`, `bx1=cw*0.10`, `bx2=cw*0.90`) where plates are mounted.
3. **Contrast-Adaptive Preprocessing**:
   - 3x Bicubic interpolation scaling + CLAHE (Contrast Limited Adaptive Histogram Equalization) + bilateral filtering to preserve edges while removing sensor noise.
4. **Accelerated Background Thread Cadence**:
   - Submits background neural OCR tasks every **0.75 seconds** (reduced from 1.2s), providing rapid plate extraction while offloading the main HTTP response thread.
5. **Position-Specific Indian RTO Sanitizer (`sanitize_indian_plate`)**:
   - Matches standard pattern `^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$`.
   - Corrects state code optical errors (`6J`/`G1` $\to$ `GJ`, `0L` $\to$ `DL`, `M1` $\to$ `MH`).
   - Converts character-digit confusions based on character index (positions 3–4 must be numbers, middle 1–3 must be letters, last 4 must be numbers).
   - Zero-Fabrication Rule: Unrecognized plates remain empty string `""` to prevent synthetic or false detections.

---

## 6. LangGraph 5-Agent Supervisor State Machine

```mermaid
stateDiagram-v2
    [*] --> PlateExtractionAgent: Raw Plate Detection
    PlateExtractionAgent --> WatchlistMatchingAgent: Sanitized Plate String
    
    state WatchlistCheck <<choice>>
    WatchlistMatchingAgent --> WatchlistCheck
    
    WatchlistCheck --> [*]: Invalid Plate Format
    WatchlistCheck --> VehicleClassificationAgent: Valid Plate

    VehicleClassificationAgent --> RouteBuildingAgent: Normalized Category
    RouteBuildingAgent --> AlertGenerationAgent: Route Coordinates & Sightings
    AlertGenerationAgent --> [*]: Threat Alert & SSE Push
```

### Agent Roles:
1. **`PlateExtractionAgent`**: Cleans noise, runs Indian RTO syntax validation, and corrects state code OCR errors.
2. **`WatchlistMatchingAgent`**: Queries Redis $O(1)$ set (`SISMEMBER watchlist <PLATE>`). Resolves threat level in $<1\text{ ms}$.
3. **`VehicleClassificationAgent`**: Maps raw detections to standard taxonomy (`car`, `truck`, `bus`, `motorcycle`, `van`, `auto`).
4. **`RouteBuildingAgent`**: Fetches multi-camera sighting history and compiles coordinates into the vehicle's trajectory.
5. **`AlertGenerationAgent`**: Computes threat severity (Sightings 1–2 on watchlist $\to$ `HIGH`; Sightings $\ge 3$ $\to$ `CRITICAL`). Emits live SSE alerts and writes to database.

---

## 7. Database Schemas & Data Storage Architecture

### Relational Tables (PostgreSQL with PostGIS / SQLite Fallback)

```sql
-- Camera Registry
CREATE TABLE IF NOT EXISTS cameras (
    camera_id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    location_geom GEOMETRY(Point, 4326),
    rtsp_url TEXT,
    hls_url TEXT,
    whep_url TEXT,
    zone_id VARCHAR(64) DEFAULT 'zone-central',
    status VARCHAR(32) DEFAULT 'active',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- ANPR Sighting Events
CREATE TABLE IF NOT EXISTS anpr_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    camera_id VARCHAR(64) NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
    plate_number VARCHAR(32) NOT NULL,
    confidence FLOAT DEFAULT 0.0,
    vehicle_type VARCHAR(32) DEFAULT 'car',
    pts_ms BIGINT DEFAULT 0,
    bbox JSONB,
    detected_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_anpr_events_plate ON anpr_events(plate_number);
CREATE INDEX idx_anpr_events_camera ON anpr_events(camera_id);
CREATE INDEX idx_anpr_events_detected_at ON anpr_events(detected_at DESC);

-- Vehicle Trajectory Routes
CREATE TABLE IF NOT EXISTS vehicle_routes (
    plate_number VARCHAR(32) PRIMARY KEY,
    sighting_count INT DEFAULT 1,
    first_sighting TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    last_sighting TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    route_geom GEOMETRY(LineString, 4326),
    camera_sequence JSONB DEFAULT '[]'::jsonb,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Watchlist Targets
CREATE TABLE IF NOT EXISTS watchlist (
    plate_number VARCHAR(32) PRIMARY KEY,
    reason TEXT NOT NULL,
    severity VARCHAR(32) DEFAULT 'HIGH',
    added_by VARCHAR(64) DEFAULT 'operator',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Alerts Log
CREATE TABLE IF NOT EXISTS alerts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    plate_number VARCHAR(32) NOT NULL,
    camera_id VARCHAR(64) NOT NULL,
    severity VARCHAR(32) NOT NULL,
    message TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

---

## 8. REST & Streaming API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/cameras` | List all registered cameras in the grid. |
| `POST` | `/api/cameras` | Register a new camera stream endpoint. |
| `PATCH` | `/api/cameras/{id}/location` | Update camera GPS latitude and longitude dynamically. |
| `POST` | `/api/cameras/{id}/whep` | WHEP signaling proxy exchanging WebRTC SDP offer/answer with MediaMTX. |
| `POST` | `/api/cameras/{id}/detect` | Real-time frame inference endpoint receiving 640x360 JPEG and returning vehicle bboxes, styles, and plates. |
| `GET` | `/api/cameras/{id}/events` | Fetch all historical and live sighting events detected by this camera. |
| `GET` | `/api/cameras/{id}/live` | Fallback MJPEG CCTV video stream (`multipart/x-mixed-replace`). |
| `POST` | `/api/ingest` | Main video worker ingestion endpoint (stores sighting, pushes to Kafka, invokes LangGraph). |
| `GET` | `/api/alerts` | Server-Sent Events (SSE) live push stream emitting instant threat JSON cards. |
| `GET` | `/api/alerts/history` | Retrieve historical threat alerts stored in database. |
| `GET` | `/api/vehicle/{plate}` | Reconstruct full multi-camera route trajectory, timestamps, and GeoJSON coordinates. |
| `GET` | `/api/watchlist` | List active watchlist target plates. |
| `POST` | `/api/watchlist` | Add license plate to watchlist (immediately syncs to Redis hot cache). |
| `DELETE` | `/api/watchlist/{plate}` | Remove license plate from watchlist and Redis hot cache. |
| `GET` | `/api/export` | Export Criterion 01 compliant ANPR sightings CSV report. |
| `GET` | `/api/health` | System diagnostics verifying Database, Redis, and Kafka broker health. |

---

## 9. Frontend Command Center & Tactical Video Wall Inspector

```mermaid
flowchart TD
    subgraph VideoWallModule["📹 Tactical Video Wall & Inspector"]
        Grid["Surveillance Matrix Grid<br/>(Clean 2x3 Multi-Camera Tiles)"]
        InspectBtn["Click 'Inspect' / Tile"]
        Inspector["High-Definition Live Inspector Window<br/>• Smooth 60 FPS WebRTC Video<br/>• 60 FPS Tactical Canvas HUD<br/>• Background Camera Detections Paused"]
        SidePanel["Live ANPR Sighting Side Panel<br/>• Real-time Vehicle Passing Feed<br/>• Vehicle Category Badges<br/>• Detected Plate & Confidence<br/>• 1-Click 'GIS' Trajectory Button"]

        Grid --> InspectBtn --> Inspector
        Inspector --- SidePanel
    end

    subgraph GISModule["🗺️ Leaflet GIS Command Portal"]
        GISMap["Interactive CARTO Map Canvas"]
        Radar["Pulsing Red 'Live Intercept' Beacon"]
        Polyline["Dynamic Trajectory Polyline<br/>(Red = Threat, Cyan = Normal)"]
        Popups["Camera Markers with Live WebRTC Video"]

        GISMap --- Radar
        GISMap --- Polyline
        GISMap --- Popups
    end

    SidePanel -->|"1-Click 'GIS' Hop"| GISModule
```

### Key UI Capabilities:
1. **Interactive Camera Inspector**: Expanding any camera presents an unobstructed HD video viewport with real-time HUD overlays and an accompanying **ANPR Sighting & Vehicle Timeline Side Panel**.
2. **Dynamic GIS Trajectory Rendering**: Tracing a vehicle highlights the entire route across Gujarat cameras using an animated dashed polyline and places a pulsing `📡 LIVE INTERCEPT` radar beacon over the latest intercept point.
3. **Live WebRTC Camera Popups**: Clicking any camera marker on the map opens a popup with live WebRTC video and recent sightings.
4. **Threat Alert Panel**: Real-time SSE alert cards with color-coded severity badges (`HIGH`, `CRITICAL`) and instant audio alert sounds.

---

## 10. Sentinel Camera Grid & Stream Ingestion Protocol

* **RTSP Endpoint Format**: `rtsp://<host>:8554/live/<camera_id>`
* **Forced TCP Transport**: `os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"`
* **Monotonic PTS Derivation**: Timestamps derived exclusively from `cv2.CAP_PROP_POS_MSEC`.
* **Loop Discontinuity Recovery**: Automatically detects Sentinel feed loop resets (`pts_ms < last_pts_ms - 2000`) and adjusts time offsets seamlessly.

### Pre-Configured Camera Catalog (`cameras_catalogue.json`):
Covers 30+ strategic transit corridors across Gujarat including Ahmedabad, Gandhinagar, Rajkot, Surat, Navsari, Patan, Junagadh, Veraval, and Kutch.

---

## 11. Grid Transit Simulator & Test Harness

Simulates vehicles driving through the camera grid in real-time without physical cameras:
```bash
# Simulates target GJ05ST9999 driving past cam01 -> cam02 -> cam03 -> cam04 -> cam08
.\venv\Scripts\python.exe backend/workers/simulator.py --plate GJ05ST9999 --delay 2.0
```

---

## 12. Deployment, Infrastructure & Edge Scaling (80k Cameras)

```mermaid
flowchart TD
    subgraph EdgeNodes["District Edge Nodes (33 Districts / ~80,000 Cameras)"]
        E1["NVIDIA Jetson Orin Edge Node<br/>Local DeepStream & TensorRT YOLOv8"]
        C1["Camera Grid (Local RTSP on LAN)"]
        C1 --> E1
    end

    subgraph CentralHub["State Command Center (Gandhinagar SDC)"]
        Kafka["Central Kafka Stream"]
        PostGIS[("PostgreSQL + PostGIS Cluster")]
        Redis[("Redis Enterprise Hot Cache")]
        Backend["FastAPI Backend Cluster"]
        UI["React 18 Leaflet GIS Command Wall"]

        Kafka --> Backend
        Backend <--> PostGIS & Redis
        Backend --> UI
    end

    E1 -->|"Metadata Only: ~0.2 KB/s per camera<br/>(7,500x Bandwidth Reduction)"| Kafka
```

* **Bandwidth Comparison**:
  - Centralized raw video streaming: 80,000 cameras $\times$ 1.5 MB/s = **120 GB/s WAN bandwidth** (impossible).
  - Federated Edge metadata streaming: 80,000 cameras $\times$ 0.2 KB/s = **16 MB/s total WAN bandwidth** (**7,500x bandwidth reduction**).

---

## 13. Automated Verification & Hackathon Criteria Mapping

### 13.1 Pytest Suite (16 Automated Unit & Pipeline Tests)
```bash
.\venv\Scripts\pytest.exe -v backend/tests/
```
Verifies camera registration, watchlist synchronization, LangGraph supervisor transitions, route reconstruction, YOLO detection formatting, and OCR sanitization.

### 13.2 Automated End-to-End Verification (`verify_e2e.py`)
```bash
.\venv\Scripts\python.exe backend/tests/verify_e2e.py
```
Executes 7 sequential integration checks: Health probe $\to$ Camera registration $\to$ Watchlist hot-cache insertion $\to$ Sighting ingestion $\to$ PostGIS route calculation $\to$ Threat alert dispatch $\to$ Criterion 01 CSV export.

---

## 14. Developer Installation, Operations & Troubleshooting

### Local Run (Windows / Linux / macOS)
```bash
# 1. Setup Backend
python -m venv venv
.\venv\Scripts\activate      # Linux/macOS: source venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000

# 2. Setup Frontend
cd frontend
npm install
npm run dev                  # http://localhost:3000
```

---
*Documentation updated for Sentinel ANPR Platform v2.5 with smooth live video streaming & high-sensitivity vehicle classification.*
