# Sentinel — Master Project Documentation

**Sentinel** is an end-to-end, GPU-accelerated **Automatic Number Plate Recognition (ANPR)** and multi-camera surveillance platform. It combines a **FastAPI + YOLOv8 + ByteTrack + Dual-Engine OCR** computer vision backend with a **React 18 + Vite** command dashboard, **PostgreSQL/SQLite** persistence, and **Redis** `O(1)` hot-watchlist alerting.

---

## Table of Contents
1. [System Architecture & Dataflow](#1-system-architecture--dataflow)
2. [Complete Repository & File Reference](#2-complete-repository--file-reference)
3. [Computer Vision & ANPR Pipeline Deep Dive](#3-computer-vision--anpr-pipeline-deep-dive)
   - [3.1 ONNX / CUDA Inference (`anpr_onnx.py`)](#31-onnx--cuda-inference-anpr_onnxpy)
   - [3.2 Multi-Object Tracking (`anpr_tracking.py`)](#32-multi-object-tracking-anpr_trackingpy)
   - [3.3 Quality Gate, Bounded Execution & Thermal Guard (`anpr_runtime.py`)](#33-quality-gate-bounded-execution--thermal-guard-anpr_runtimepy)
   - [3.4 Read Lifecycle, Sweet-Spot Scoring & Finalization (`anpr_reads.py`)](#34-read-lifecycle-sweet-spot-scoring--finalization-anpr_readspy)
   - [3.5 Stream Workers, OCR Ensemble & Capture Archiving (`video_streamer.py`)](#35-stream-workers-ocr-ensemble--capture-archiving-video_streamerpy)
   - [3.6 ONNX Model Export (`export_anpr_models.py`)](#36-onnx-model-export-export_anpr_modelspy)
4. [Database Schema, Schemas & Redis Caching](#4-database-schema-schemas--redis-caching)
5. [Complete Backend API Reference](#5-complete-backend-api-reference)
6. [Frontend Command Center Architecture](#6-frontend-command-center-architecture)
7. [Infrastructure, Docker, Kubernetes & DeepStream](#7-infrastructure-docker-kubernetes--deepstream)
8. [Environment Configuration Reference (`.env.example`)](#8-environment-configuration-reference-envexample)
9. [Testing, Verification & Operations](#9-testing-verification--operations)

---

## 1. System Architecture & Dataflow

### 1.1 High-Level System Topology

```mermaid
flowchart TD
    subgraph Sources["1. Video & Feed Sources"]
        RTSP["Live Camera Streams (RTSP / WebRTC WHEP / Webcam)"]
        FILES["Local Project Feeds (custom_feeds / MP4 / AVI / MKV)"]
    end

    subgraph Backend["2. Sentinel Backend (FastAPI + Uvicorn :8000)"]
        HUB["CameraStreamHub & CameraCaptureWorker"]
        DET["YOLOv8 Vehicle & Plate Detector (ONNX CUDA / PyTorch)"]
        NMS["Class-Agnostic NMS & ByteTrack Tracker"]
        GATE["Sweet-Spot Capture & Quality Gate (VoL / FFT)"]
        OCR["Dual OCR (FastPlateOCR + RapidOCR / Cloud Vision LLM)"]
        REST["FastAPI Endpoints (REST, MJPEG, SSE, WHEP Proxy)"]
    end

    subgraph Storage["3. Persistence & Hot Cache"]
        REDIS[("Redis 7 (O(1) Watchlist Set & Memory Fallback)")]
        DB[("PostgreSQL 15 / SQLite (5 Core Tables)")]
        CAP["Local Disk (captured_vehicles/ live & custom)"]
    end

    subgraph Frontend["4. Command Center UI (Nginx + React 18 :3000)"]
        VW["Live Video Wall & Full-Screen Inspector"]
        GIS["GIS Tracking & Route Reconstruction (Leaflet)"]
        AL["Active Threats, Watchlist & Vehicle Search"]
        AD["Camera Registry & System Health"]
    end

    RTSP & FILES --> HUB
    HUB --> DET
    DET --> NMS
    NMS --> GATE
    GATE -->|"Best Sharp Full-Vehicle Crop"| OCR
    GATE -->|"Vehicle + 4x Plate Crop"| CAP
    OCR --> REST
    REST <-->|"Sub-ms Plate Lookup"| REDIS
    REST <-->|"Async SQLAlchemy"| DB
    REST -->|"Nginx /api/* Reverse Proxy (Port 3000 -> 8000)"| Frontend
```

### 1.2 End-to-End Request & Stream Lifecycle
1. **Startup (`backend/main.py` lifespan):**
   - Initializes database tables (`init_db()`), connects to Redis (`RedisCache.connect()`), loads existing watchlist plates into the Redis/memory set, warms up CUDA YOLOv8 and OCR models (`warmup_cuda_models()`), and seeds default cameras from `OFFICIAL_SENTINEL_CATALOG` / `cameras_catalogue.json` if empty.
2. **Stream Ingestion & Tracking:**
   - Frames enter either from `CameraCaptureWorker` (server-side RTSP/custom feed workers) or from browser frames posted to `/api/cameras/{camera_id}/detect` and `/api/cameras/{camera_id}/ocr-crop`.
   - `OnnxYolo` (or Ultralytics YOLO fallback) runs vehicle detection (`640x640`) and plate localization (`320x320`), followed by class-agnostic NMS and `supervision.ByteTrack` (`supervision==0.25.0`) tracking.
3. **Quality Gate & Sweet-Spot Selection:**
   - Each tracked vehicle is scored by `anpr_reads._quality` using native-resolution Laplacian variance, frame-edge clipping penalties, bounding-box scale readiness, and plate-box confidence.
   - `anpr_runtime.quality_gate` verifies minimum plate pixel dimensions, Laplacian variance (`vol_thresh`), and centered 2D FFT high-frequency magnitude ratio (`fft_thresh`).
4. **OCR Recognition & Watchlist Dispatch:**
   - Accepted plate crops are deskewed, upscaled 4x, and evaluated by **FastPlateOCR (CCT-XS ONNX)** and **RapidOCR (PP-OCRv4)** (plus optional **Gemini / Groq / OpenAI** vision fallback).
   - Validated plates are normalized (`sanitize_indian_plate` / `_recover_10char_indian_hsrp`), persisted to `anpr_events` and `vehicle_routes`, and checked in `O(1)` against Redis (`watchlist`). Matches create an `Alert` record and push to the UI alert stream.

---

## 2. Complete Repository & File Reference

### 2.1 Root Directory
| File / Directory | Purpose |
|---|---|
| [docker-compose.yml](file:///c:/Hackathon/docker-compose.yml) | Orchestrates `sentinel-postgres`, `sentinel-redis`, `sentinel-backend`, and `sentinel-frontend` |
| [.env.example](file:///c:/Hackathon/.env.example) | Template for all backend, AI pipeline, OCR, and `VITE_*` frontend variables |
| [cameras_catalogue.json](file:///c:/Hackathon/cameras_catalogue.json) | Camera metadata catalogue |
| [LICENSE](file:///c:/Hackathon/LICENSE) | Proprietary All Rights Reserved copyright notice |
| [README.md](file:///c:/Hackathon/README.md) | Project quickstart, architecture overview, and links |
| `start_local.bat` / `stop_local.bat` | Local Windows launchers for running Uvicorn + Vite outside Docker |
| `yolov8n.pt` | Base YOLOv8 nano vehicle detection weights |

### 2.2 Backend (`backend/`)
| File | Lines | Responsibility |
|---|---|---|
| [backend/main.py](file:///c:/Hackathon/backend/main.py) | ~1,490 | FastAPI app initialization, lifespan hooks, and all REST/MJPEG/SSE/WHEP routes |
| [backend/Dockerfile](file:///c:/Hackathon/backend/Dockerfile) | — | Python 3.11 + CUDA PyTorch + FFmpeg/OpenCV + Uvicorn image |
| [backend/requirements.txt](file:///c:/Hackathon/backend/requirements.txt) | 38 | Core dependencies (`fastapi`, `sqlalchemy`, `redis`, `ultralytics`, `supervision==0.25.0`, `fast-plate-ocr[onnx]`, `rapidocr-onnxruntime`, `onnxruntime-gpu`) |
| [backend/models/database.py](file:///c:/Hackathon/backend/models/database.py) | 95 | SQLAlchemy ORM models (`Camera`, `Watchlist`, `ANPREvent`, `Alert`, `VehicleRoute`) |
| [backend/models/schemas.py](file:///c:/Hackathon/backend/models/schemas.py) | 137 | Pydantic v2 schemas for cameras, events, watchlist, alerts, routes, health, and live settings |
| [backend/utils/database.py](file:///c:/Hackathon/backend/utils/database.py) | 340 | Async database repository class (`Database`) and CSV/report helpers |
| [backend/utils/redis_cache.py](file:///c:/Hackathon/backend/utils/redis_cache.py) | 104 | Async Redis client (`RedisCache`) with `sadd`/`sismember`/`srem`/`smembers` and automatic in-memory fallback |
| [backend/utils/sentinel_client.py](file:///c:/Hackathon/backend/utils/sentinel_client.py) | 235 | Upstream CCTV grid client (`SentinelCameraGridClient`) building authenticated RTSP/HLS/WHEP URLs |
| [backend/utils/anpr_onnx.py](file:///c:/Hackathon/backend/utils/anpr_onnx.py) | 200 | `OnnxYolo` fixed-shape CUDA ONNX Runtime wrapper with IO-binding and CPU YOLO recovery |
| [backend/utils/anpr_tracking.py](file:///c:/Hackathon/backend/utils/anpr_tracking.py) | 298 | `CameraTrackers` managing per-camera `sv.ByteTrack` instances and monotonic process-wide track IDs |
| [backend/utils/anpr_runtime.py](file:///c:/Hackathon/backend/utils/anpr_runtime.py) | 310 | CPU `quality_gate`, `BoundedExecutor` backpressure queue, and NVML `ThermalThrottle` |
| [backend/utils/anpr_reads.py](file:///c:/Hackathon/backend/utils/anpr_reads.py) | 479 | `ReadCoordinator` track scoring, OCR retry scheduling, best-read ranking, and track finalization |
| [backend/utils/video_streamer.py](file:///c:/Hackathon/backend/utils/video_streamer.py) | ~5,380 | Core streaming engine: capture workers, MJPEG hub, detection, OCR ensemble, plate sanitization, and capture archiving |
| [backend/scripts/export_anpr_models.py](file:///c:/Hackathon/backend/scripts/export_anpr_models.py) | 85 | Exports `yolov8n.pt` (`640x640`) and `license_plate_detector.pt` (`320x320`) to FP16-internal ONNX opset 17 |
| [backend/db/schema.sql](file:///c:/Hackathon/backend/db/schema.sql) / [migrations.py](file:///c:/Hackathon/backend/db/migrations.py) | — | SQL schema and lightweight migration utilities |

### 2.3 Frontend (`frontend/`)
| File | Lines | Responsibility |
|---|---|---|
| [frontend/Dockerfile](file:///c:/Hackathon/frontend/Dockerfile) | 20 | Multi-stage Node 20 build -> Nginx Alpine runtime on port `3000` |
| [frontend/nginx.conf](file:///c:/Hackathon/frontend/nginx.conf) | 33 | SPA fallback (`try_files`) + `/api/` reverse proxy to `http://backend:8000` (`250M` max body) |
| [frontend/index.html](file:///c:/Hackathon/frontend/index.html) | 20 | Loads `Inter`, `JetBrains Mono`, and Leaflet CSS |
| [frontend/src/App.jsx](file:///c:/Hackathon/frontend/src/App.jsx) | ~348 | Root layout, sidebar nav, telemetry bar, live threat toast, and polling loops |
| [frontend/src/App.css](file:///c:/Hackathon/frontend/src/App.css) | ~5,500 | Unified dark command theme (`--surface-*`, `--hairline-*`, `--font-mono`) and per-page styling |
| [frontend/src/components/VideoWall.jsx](file:///c:/Hackathon/frontend/src/components/VideoWall.jsx) | ~3,730 | Live camera matrix, AI HUD canvas overlay, custom video modal, captures browser, and split-screen live inspector |
| [frontend/src/components/GISMap.jsx](file:///c:/Hackathon/frontend/src/components/GISMap.jsx) | 571 | Leaflet map with basemap switcher, camera popups, live detection markers, and multi-hop route polylines |
| [frontend/src/components/AlertPanel.jsx](file:///c:/Hackathon/frontend/src/components/AlertPanel.jsx) | 104 | Severity-filtered alert list (`ALL`, `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) |
| [frontend/src/components/WatchlistManager.jsx](file:///c:/Hackathon/frontend/src/components/WatchlistManager.jsx) | 204 | Target plate creation/deletion form and active watchlist table |
| [frontend/src/components/VehicleSearch.jsx](file:///c:/Hackathon/frontend/src/components/VehicleSearch.jsx) | 187 | Plate search, live detection quick-tags, sighting KPIs, and transit timeline table |
| [frontend/src/components/CameraRegistry.jsx](file:///c:/Hackathon/frontend/src/components/CameraRegistry.jsx) | 84 | Bulk CSV camera onboarding portal |
| [frontend/src/components/SystemHealth.jsx](file:///c:/Hackathon/frontend/src/components/SystemHealth.jsx) | 159 | Frame-verified camera health KPIs, CSV report downloads, and stream status table |

---

## 3. Computer Vision & ANPR Pipeline Deep Dive

```mermaid
flowchart TD
    F["Decoded Frame (BGR uint8)"] --> V["YOLOv8 Vehicle Detector (640x640)"]
    V --> NMS["Class-Agnostic NMS"]
    NMS --> BT["CameraTrackers (sv.ByteTrack)"]
    BT --> P["YOLOv8 Plate Localizer (320x320)"]
    P --> Q["_quality() + quality_gate() (VoL & FFT)"]
    Q -->|"FAIL (Blurry / Clipped / Too Small)"| WAIT["Hold Track & Wait for Sharper Frame"]
    Q -->|"PASS (Sweet-Spot Full Vehicle + Plate)"| ARCH["Save Vehicle & 4x Plate Crop"]
    Q -->|"PASS"| EX["BoundedExecutor (max_workers + max_queue)"]
    EX --> OCR["FastPlateOCR + RapidOCR (+ Optional Cloud LLM)"]
    OCR --> NORM["sanitize_indian_plate() & Best-Read Ranking"]
    NORM --> PUB["Persist ANPREvent + Update VehicleRoute + Redis Watchlist Check"]
```

### 3.1 ONNX / CUDA Inference (`anpr_onnx.py`)
`OnnxYolo` provides a drop-in `.predict(image, **kwargs)` interface matching Ultralytics YOLO while bounding GPU memory:
- **Strict Graph Validation:** Verifies single input `(1, 3, size, size)`, FP32 I/O (`tensor(float)`), static output shape `(1, classes + 4, N)`, and `CUDAExecutionProvider` availability.
- **IO-Binding & Arena Cap:** Pre-allocates CUDA `OrtValue` input/output buffers with `gpu_mem_limit = arena_bytes` and `kSameAsRequested` to prevent unbounded VRAM growth.
- **Letterbox Preprocessing:** Pads input frames to `(size, size)` with value `114`, converts BGR to RGB NCHW float32 `/ 255.0`, and maps decoded boxes back to original frame coordinates.
- **CPU Recovery:** Calling `.to("cpu")` releases the ONNX Runtime session and buffers before lazily loading Ultralytics `YOLO(weights).to("cpu")`.

### 3.2 Multi-Object Tracking (`anpr_tracking.py`)
`CameraTrackers` isolates `supervision.ByteTrack` (`supervision==0.25.0`) state per `camera_id` behind an `RLock`:
- **Validations:** Rejects non-finite coordinates, invalid confidence (`<= 0.1` or `> 1`), or invalid class IDs; clips boxes to `(height, width)` and caps per-frame detections (`max_detections=100`, sorted stably by confidence).
- **Monotonic Process-Wide IDs:** Maps internal ByteTrack IDs to globally unique, never-reused `external_id` integers via `_id_counter`.
- **Track Telemetry:** Tracks `created_step`, `last_step`, `age`, and `consecutive` uninterrupted observed updates, returning `(observed, lost)` lists so `ReadCoordinator` knows when a vehicle has exited the scene.

### 3.3 Quality Gate, Bounded Execution & Thermal Guard (`anpr_runtime.py`)
- **`quality_gate(crop, vol_thresh=100.0, fft_thresh=0.15, min_w=80, min_h=20, enabled=True)`:**
  1. Validates `uint8` non-empty 2D/3D array and checks `w >= min_w`, `h >= min_h`.
  2. Computes **Variance of Laplacian (VoL):** `cv2.Laplacian(gray, cv2.CV_64F).var()`.
  3. Computes **Centered 2D FFT High-Frequency Ratio:** Magnitude sum outside radius `int(0.2 * min(h, w))` divided by total magnitude sum.
  4. Returns `(accepted, metadata)` with reason (`accepted`, `too_small`, `blurry_vol`, `blurry_fft`, `invalid_crop`, or `disabled`).
- **`BoundedExecutor`:** Uses a `threading.BoundedSemaphore(max_workers + max_queue)` around `ThreadPoolExecutor` so `try_submit()` returns `None` immediately when saturated—preventing memory blowups on slow OCR bursts.
- **`ThermalThrottle`:** Polls NVIDIA NVML (`pynvml` / `nvidia-ml-py` with `nvidia-smi` fallback) every `poll_interval_seconds` to monitor GPU temperature (`warm_c`, `hot_c`, `recover_c`) and free VRAM, pacing or shedding load if the GPU overheats.

### 3.4 Read Lifecycle, Sweet-Spot Scoring & Finalization (`anpr_reads.py`)
`ReadCoordinator` manages the lifecycle of every tracked vehicle from first appearance to final output:
- **Sweet-Spot Framing Score (`_quality`):**
  - **Edge Clipping Penalty:** Multiplies score by `0.35` if any box edge touches the outer frame boundary (`x1 <= 0.008`, `y1 <= 0.008`, `x2 >= 0.992`, `y2 >= 0.988`), or `0.65` if `y2 >= 0.968`, ensuring half-cut vehicles never beat full-vehicle captures.
  - **Scale & Sweet-Spot Bonus:** Scales reward by `(box_area_ratio / 0.022)^0.72` (capped at `4.2`) and applies a `1.40x` bonus when `y2` is in the optimal `0.50..0.96` zone.
  - **Localized Plate Bonus:** Applies a `2.6 + plate_conf * 1.8` multiplier when an actual YOLO plate bounding box is localized inside the vehicle.
- **Retry & Consensus Lifecycle:**
  - Schedules OCR up to `max_attempts`, requiring `retry_gap_seconds` or `retry_sharpness_gain` between retries.
  - Finalizes a track early when `stable_frames` consecutive consistent high-confidence reads agree (`final_confidence`), or when the track is lost by `ByteTrack`.

### 3.5 Stream Workers, OCR Ensemble & Capture Archiving (`video_streamer.py`)
`video_streamer.py` orchestrates live/custom video feeds and detection pipelines:
- **`CameraCaptureWorker` & `CameraStreamHub`:** Maintain active OpenCV/FFmpeg RTSP (`rtsp_transport;tcp`) or `.mp4` capture loops, track per-camera `last_frame_at` timestamps for `get_camera_stream_health()`, and serve MJPEG streams via `generate_camera_mjpeg()`.
- **Feed Control State:** Supports global pause/resume (`stop_all_camera_feeds`, `resume_camera_feeds`), per-camera pause (`set_camera_pause_state`), `set_single_feed_mode`, and `set_custom_video_mode`.
- **Plate Enhancement & OCR:**
  - `deskew_plate_image()` and `enhance_plate_crop()` (4x cubic upscale + CLAHE contrast + unsharp masking) prepare cropped plates.
  - `_extract_plate_via_local_ai_ensemble()` runs **FastPlateOCR (CCT-XS)** and **RapidOCR (PP-OCRv4)** with `_recover_10char_indian_hsrp()` and `sanitize_indian_plate()` regex/character-confusion correction.
  - Optional Cloud Vision LLMs (`_extract_plate_via_gemini_vision`, `_extract_plate_via_groq_vision`, `_extract_plate_via_gpt_vision`) support rate-limit cooldowns and multi-attribute extraction (vehicle make/model/color/plate).
- **Capture Archiving:** `_save_vehicle_capture_to_camera_folder()` and `_save_anpr_capture()` persist full-vehicle snapshots and 4x plate crops under `captured_vehicles/` (separated into live vs custom camera folders).

### 3.6 ONNX Model Export (`export_anpr_models.py`)
Exports `yolov8n.pt` (`640x640`) and `backend/assets/license_plate_detector.pt` (`320x320`) to static batch-1 ONNX opset 17 graphs with FP32 I/O and FP16 internal weights (`float16.convert_float_to_float16(..., keep_io_types=True)`).

---

## 4. Database Schema, Schemas & Redis Caching

Defined in [backend/models/database.py](file:///c:/Hackathon/backend/models/database.py) and [backend/utils/database.py](file:///c:/Hackathon/backend/utils/database.py):

### 4.1 SQLAlchemy Tables
1. **`cameras`**
   - `id` (UUID PK), `camera_id` (String(50), unique, indexed), `name` (String(255)), `latitude` (Float), `longitude` (Float), `rtsp_url`, `hls_url`, `whep_url`, `zone_id`, `status`, `installation_date`, `maintenance_status`, `vendor_name`, `storage_type`, `retention_days`, `department_owner`, `last_seen`, `created_at`, `updated_at`.
2. **`watchlist`**
   - `id` (UUID PK), `plate_number` (String(20), unique, indexed), `severity` (String(50), indexed), `reason` (Text), `added_by` (String(255)), `created_at`, `expires_at`.
3. **`anpr_events`**
   - `id` (UUID PK), `camera_id` (String(50), indexed), `plate_number` (String(20), indexed), `confidence` (Float), `vehicle_type` (String(50)), `pts_ms` (BigInteger), `detected_at` (DateTime TZ, indexed), `bbox` (JSON `[x1, y1, x2, y2]`).
4. **`alerts`**
   - `id` (UUID PK), `event_id` (UUID, nullable), `plate_number` (String(20), indexed), `camera_id` (String(50)), `severity` (String(50), indexed), `message` (Text), `acknowledged` (Boolean), `created_at` (DateTime TZ, indexed).
5. **`vehicle_routes`**
   - `id` (UUID PK), `plate_number` (String(20), unique, indexed), `first_sighting`, `last_sighting`, `sighting_count` (Integer), `camera_sequence` (JSON list of `{camera_id, timestamp, lat, lng, pts_ms}`).

### 4.2 Redis Hot Cache (`RedisCache`)
- Uses `redis.asyncio` with a 2-second socket timeout.
- Stores watchlist plates in a Redis Set (`SADD`, `SISMEMBER`, `SREM`, `SMEMBERS`) for sub-millisecond `O(1)` lookup on every OCR read.
- Automatically degrades to an in-process Python `set` dictionary (`_fallback_memory`) if Redis is unreachable, ensuring local dev or standalone runs never crash.

---

## 5. Complete Backend API Reference

All routes are defined in [backend/main.py](file:///c:/Hackathon/backend/main.py). Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### 5.1 Cameras, Streams & Runtime
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/cameras` | List all registered cameras (`List[CameraResponse]`) |
| `POST` | `/api/cameras` | Register or upsert a camera (`CameraCreate`) |
| `PATCH` | `/api/cameras/{camera_id}/location` | Update `latitude` and `longitude` for a camera |
| `GET` | `/api/cameras/health` | Return frame-observed live health (`Online`, `Offline`, `Idle`, `frame_age_seconds`) |
| `GET` | `/api/cameras/{camera_id}/live` | MJPEG stream with bounding boxes & HUD overlays |
| `GET` | `/api/cameras/{camera_id}/raw` | Raw MJPEG stream without overlays |
| `GET`/`HEAD` | `/api/cameras/{camera_id}/video` | Video stream endpoint |
| `POST` | `/api/cameras/{camera_id}/whep` | WebRTC WHEP SDP offer/answer proxy |
| `POST` | `/api/cameras/{camera_id}/detect` | Run YOLOv8 + ByteTrack detection on uploaded frame bytes |
| `POST` | `/api/cameras/{camera_id}/ocr-crop` | Run high-res OCR + watchlist check on a cropped vehicle/plate frame |
| `GET` | `/api/cameras/{camera_id}/events` | Recent sightings for a single camera (`limit`) |
| `GET` | `/api/anpr/runtime` | ANPR queue depth, thermal state, and worker diagnostics |

### 5.2 Custom Feeds, Captures & Feed Controls
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/custom-feeds` | Scan and list `.mp4` videos in `custom_feeds/` |
| `POST` | `/api/custom-feeds/select` | Enable/disable custom video mode and assign default/per-camera videos |
| `POST` | `/api/custom-feeds/upload` | Upload a new `.mp4` feed into `custom_feeds/` |
| `GET`/`HEAD` | `/api/custom-feeds/stream` | Range-capable video streaming for custom `.mp4` files |
| `GET` | `/api/captures` | List saved vehicle/plate capture folders and images (`camera_id`, `limit`, `source=live\|custom`) |
| `GET` | `/api/captures/image` | Serve a saved JPEG capture (`camera_id`, `filename`, `source`) |
| `GET` | `/api/feeds/status` | Current pause/stop/single-feed state |
| `POST` | `/api/feeds/stop-all` | Stop all live and custom camera feeds |
| `POST` | `/api/feeds/resume` | Resume all feeds or a specific `camera_id` |
| `POST` | `/api/feeds/pause` | Pause a specific `camera_id` |
| `POST` | `/api/feeds/single-mode` | Toggle Single Feed isolation mode |

### 5.3 Watchlist, Alerts, Tracking & Registry
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/events` | Recent verified ANPR sightings across the grid (`limit`) |
| `GET` | `/api/vehicle/{plate}` | Full `VehicleRouteResponse` (sightings, coordinates, `camera_sequence`) |
| `GET` | `/api/watchlist` | List all active watchlist targets |
| `POST` | `/api/watchlist` | Add target plate to PostgreSQL/SQLite + Redis hot cache |
| `DELETE` | `/api/watchlist/{plate}` | Remove target plate from DB + Redis |
| `GET` | `/api/alerts` | Server-Sent Events (SSE) real-time alert stream |
| `GET` | `/api/alerts/history` | Recent historical watchlist alerts (`limit`) |
| `POST` | `/api/registry/bulk-upload` | Bulk onboard cameras from a CSV file |

### 5.4 Reports, Settings, System & Integrations
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/reports/gap-analysis` | Download camera geographic coverage gap CSV |
| `GET` | `/api/reports/detections` | Download raw ANPR detection logs CSV |
| `GET` | `/api/export` | Download ANPR export CSV (`limit`) |
| `GET` / `POST` | `/api/settings/live-source` | Read or update stream mode, credentials, OCR engine mode, and Cloud LLM keys |
| `POST` | `/api/settings/upload-custom-feed` | Upload global custom feed override |
| `POST` | `/api/settings/cameras/{camera_id}/upload-custom-feed` | Upload per-camera custom feed override |
| `GET` | `/api/health` | Basic service health (`HealthResponse`) |
| `GET` | `/api/health/detailed` | Detailed DB, Redis, model, and worker health |
| `GET` | `/api/logs` | Tail recent backend log lines (`lines`) |
| `GET` | `/api/integrations/status` | External adapter status |
| `GET` | `/api/vahan/{plate}`, `/api/sarthi/{plate}`, `/api/egujcop/{plate}` | Mock government database verification adapters (`/mock/vahan/{plate}`, `/mock/egujcop/{plate}`) |
| `GET` | `/api/demo/scenario` | Demo scenario payload |

---

## 6. Frontend Command Center Architecture

### 6.1 Shell & Theme ([App.jsx](file:///c:/Hackathon/frontend/src/App.jsx), [App.css](file:///c:/Hackathon/frontend/src/App.css))
- **Layout:** Persistent `256px` left sidebar (`LIVE SURVEILLANCE`, `THREAT INTELLIGENCE`, `ADMINISTRATION`), `58px` top telemetry bar (`NODES`, `OCR LOGS`, `HITS`, `TIME` in UTC `JetBrains Mono`), and a full-height `.enterprise-viewport`.
- **Polling Architecture:** Polls `/api/cameras` (20s), `/api/watchlist` (6s), `/api/events?limit=50` (3s), and `/api/alerts/history?limit=100` (2.5s) using non-blocking JSON requests to avoid HTTP/1.1 connection-pool exhaustion across tabs.
- **Live Threat Toast:** Automatically detects newly arrived alert IDs and renders a dismissible `.threat-toast` banner for 8 seconds.

### 6.2 Views & Components
- **Live Video Wall ([VideoWall.jsx](file:///c:/Hackathon/frontend/src/components/VideoWall.jsx)):**
  - Displays cameras in configurable grids (`2x3`, `2x4`, `3x4`, `All 30`), identified cleanly by `CAM**` ID badges.
  - Supports **AI Detection HUD** (canvas bounding boxes + OCR labels) vs **Authenticated Live** (WebRTC WHEP with MJPEG/video fallback), **Single Feed Only** isolation, **Stop All / Resume Feeds**, **My Project Videos** modal (upload/select `custom_feeds/*.mp4`), **Captures** modal (browse vehicle snapshots & 4x plate crops), and a **Full-Screen Split Inspector** with live vehicle/plate side panel.
- **GIS Tracking ([GISMap.jsx](file:///c:/Hackathon/frontend/src/components/GISMap.jsx)):**
  - Leaflet map supporting CartoDB/OSM tile layers, live camera popups (embedded live preview + recent plates), live vehicle detection markers, and polyline trajectory rendering when tracing a selected vehicle.
- **Active Threats ([AlertPanel.jsx](file:///c:/Hackathon/frontend/src/components/AlertPanel.jsx)):**
  - Filters alerts by `ALL`, `CRITICAL`, `HIGH`, `MEDIUM`, `LOW` and provides one-click **Trace Route on Map** navigation.
- **Watchlist Manager ([WatchlistManager.jsx](file:///c:/Hackathon/frontend/src/components/WatchlistManager.jsx)):**
  - Registers and deletes target plates with severity levels and case notes, immediately updating both DB and Redis `O(1)` cache.
- **Vehicle Search ([VehicleSearch.jsx](file:///c:/Hackathon/frontend/src/components/VehicleSearch.jsx)):**
  - Queries `/api/vehicle/{plate}`, displays live detected plate quick-chips, sighting metrics, and a chronological transit timeline table.
- **Camera Registry ([CameraRegistry.jsx](file:///c:/Hackathon/frontend/src/components/CameraRegistry.jsx)):**
  - Uploads CSV files (`camera_id, name, latitude, longitude, rtsp_url, department_owner, storage_type`) to `/api/registry/bulk-upload`.
- **System Health ([SystemHealth.jsx](file:///c:/Hackathon/frontend/src/components/SystemHealth.jsx)):**
  - Polls `/api/cameras` and `/api/cameras/health` every 5 seconds, verifying live frames observed within 8 seconds, exporting Gap Analysis and Detections CSVs, and rendering per-camera stream status.

---

## 7. Infrastructure, Docker, Kubernetes & DeepStream

### 7.1 Docker Compose Stack ([docker-compose.yml](file:///c:/Hackathon/docker-compose.yml))
| Service | Container Name | Image / Build | Ports | Key Volumes & Healthcheck |
|---|---|---|---|---|
| `postgres` | `sentinel-postgres` | `postgis/postgis:15-3.3` | `5432:5432` | `postgres_data`, `./infra/docker/init.sql`; `pg_isready` |
| `redis` | `sentinel-redis` | `redis:7-alpine` | `6379:6379` | `redis_data`, AOF persistence; `redis-cli ping` |
| `backend` | `sentinel-backend` | `backend/Dockerfile` | `8000:8000` | `./custom_feeds`, `./captured_vehicles`; `curl /api/feeds/status` |
| `frontend` | `sentinel-frontend` | `frontend/Dockerfile` | `3000:3000` | Serves `/usr/share/nginx/html` + proxies `/api/` to `backend:8000` |

### 7.2 Kubernetes & DeepStream Assets
- [infra/k8s/backend-deployment.yaml](file:///c:/Hackathon/infra/k8s/backend-deployment.yaml): Kubernetes Deployment manifest for scaling backend API pods.
- [infra/k8s/deepstream-daemonset.yaml](file:///c:/Hackathon/infra/k8s/deepstream-daemonset.yaml): DaemonSet manifest for edge GPU DeepStream nodes.
- [deepstream/configs/deepstream_config.txt](file:///c:/Hackathon/deepstream/configs/deepstream_config.txt) & [deepstream/models/labels.txt](file:///c:/Hackathon/deepstream/models/labels.txt): DeepStream pipeline configuration and class labels.

---

## 8. Environment Configuration Reference (`.env.example`)

| Group | Key Variables | Purpose |
|---|---|---|
| **Upstream Grid** | `SENTINEL_EMAIL`, `SENTINEL_PASSWORD`, `SENTINEL_IP`, `SENTINEL_HLS_HOST`, `SENTINEL_RTSP_PORT`, `SENTINEL_WHEP_PORT`, `SENTINEL_CATALOG_URL` | Credentials and endpoints for upstream RTSP/HLS/WHEP camera feeds |
| **Database & Cache** | `DATABASE_URL`, `SYNC_DATABASE_URL`, `REDIS_URL` | Async/sync SQLAlchemy connection strings and Redis URL |
| **ANPR Detector & Tracker** | `ANPR_ENGINE_MODE`, `ANPR_MAX_DETECTIONS`, `ANPR_CUSTOM_IMGSZ`, `ANPR_TRACK_THRESHOLD`, `ANPR_PLATE_CONFIDENCE`, `ANPR_PLATE_IMGSZ`, `ANPR_PLATE_BOX_PAD_X`, `ANPR_PLATE_BOX_PAD_Y` | Inference resolution, ByteTrack threshold, and plate bounding-box padding |
| **Quality Gate & Capture** | `ANPR_QUALITY_ENABLED`, `ANPR_VOL_THRESHOLD`, `ANPR_FFT_THRESHOLD`, `ANPR_MIN_PLATE_WIDTH`, `ANPR_MIN_PLATE_HEIGHT`, `ANPR_CAPTURE_POLICY`, `ANPR_CUSTOM_CAPTURE_POLICY`, `ANPR_CENTER_ROI_CENTER`, `ANPR_CENTER_ROI_WIDTH` | Blur filtering thresholds and sweet-spot ROI capture policy |
| **OCR & Consensus** | `ANPR_OCR_MAX_CANDIDATES`, `ANPR_OCR_VARIANT_COUNT`, `ANPR_OCR_MIN_CONFIDENCE`, `ANPR_OCR_SINGLE_READ_CONFIDENCE`, `ANPR_OCR_STABLE_FRAMES`, `ANPR_OCR_FINAL_CONFIDENCE`, `ANPR_OCR_MAX_ATTEMPTS`, `ANPR_OCR_WORKERS`, `ANPR_OCR_QUEUE_SIZE` | OCR worker pool bounds, consensus thresholds, and retry timing |
| **Cloud Vision (Optional)** | `ANPR_VISION_PROVIDER`, `ANPR_CLOUD_FALLBACK_PROVIDERS`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `GROQ_API_KEY`, `GROQ_MODEL`, `OPENAI_API_KEY`, `OPENAI_MODEL` | Optional cloud multimodal OCR fallback and rate-limit cooldowns |
| **Thermal & Backpressure** | `ANPR_THERMAL_ENABLED`, `ANPR_THERMAL_WARM`, `ANPR_THERMAL_HOT`, `ANPR_THERMAL_RECOVER`, `ANPR_FILE_BACKPRESSURE` | GPU thermal throttling thresholds and lossless file-mode backpressure |
| **Frontend Tuning** | `VITE_ANPR_INSPECTOR_DETECT_INTERVAL_MS`, `VITE_ANPR_CUSTOM_*`, `VITE_ANPR_GRID_*`, `VITE_GROQ_API_KEY` | Build-time Vite variables controlling browser detection cadence and OCR thresholds |

---

## 9. Testing, Verification & Operations

### 9.1 Running with Docker Compose
```bash
cp .env.example .env
docker compose up -d --build
```
- **Dashboard:** `http://localhost:3000`
- **API Docs:** `http://localhost:8000/docs`
- **Rebuild Frontend Only After UI Edits:**
  ```bash
  docker compose up -d --build --no-deps frontend
  ```

### 9.2 Running Test Suites
```bash
# Backend & API tests
pytest backend/tests/

# Standalone ANPR pipeline, ONNX, tracking & runtime tests
pytest tests/

# Frontend production bundle check
cd frontend && npm run build
```

### 9.3 Additional Specialized Docs
- [docs/HLD_Architecture.md](file:///c:/Hackathon/docs/HLD_Architecture.md) — Edge-compute & integration HLD
- [docs/anpr/ARCHITECTURE.md](file:///c:/Hackathon/docs/anpr/ARCHITECTURE.md) — Bounded thread/queue/VRAM ANPR architecture specification
- [docs/anpr/BLUR_FILTER_GUIDE.md](file:///c:/Hackathon/docs/anpr/BLUR_FILTER_GUIDE.md) — Variance of Laplacian & FFT blur-filtering reference
- [docs/anpr/PIPELINE_SETUP.md](file:///c:/Hackathon/docs/anpr/PIPELINE_SETUP.md) — Reference pipeline setup & scaffold
