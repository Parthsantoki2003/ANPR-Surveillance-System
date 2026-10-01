# High-Level Design (HLD): Sentinel Statewide ANPR Framework

## 1. Hybrid Architecture (Edge-Compute Focus)
Sentinel implements a hybrid architecture combining elements from **Model 2 (Unified Viewing)** and **Model 4 (Central VMS)**. Rather than streaming raw RTSP video to a central data center, our architecture utilizes an **Edge-Compute Strategy** to drastically reduce bandwidth costs.

### 1.1 The Edge Node (NVR / Smart Camera)
*   **Edge Processing:** Local Jetson Nano or intelligent NVRs run the `video_streamer.py` daemon.
*   **Zero-Latency Pipeline:** Captures H.264/H.265 feeds, decodes using OpenCV FFmpeg, and immediately pushes frames to the onboard GPU.
*   **Inference:** YOLOv8 detects vehicles, crops bounding boxes, and detects plates. FastPlateOCR (CCT-XS) reads the text.
*   **Bandwidth Optimization:** Instead of streaming 15Mbps video, the edge node POSTs a tiny 50KB JSON payload containing the `plate_text`, `confidence`, and a highly compressed JPEG crop to the Central Command over HTTPS.

### 1.2 Central Command (FastAPI)
*   **Event Ingestion:** Asynchronous FastAPI endpoints receive millions of plate events from across the state.
*   **Watchlist O(1) Caching:** Targets are cached in an in-memory Redis cluster. Cross-referencing 80,000 edge node payloads against stolen vehicle databases takes less than 1 millisecond.
*   **Persistent Storage:** PostgreSQL (with PostGIS for mapping) permanently stores historical transit records. S3 object storage retains cold-storage images of bounding box crops.

## 2. Integration Readiness (Phase 3 Requirement)
Sentinel provides modular `Adapter Services` configured to consume and merge records from restricted Government databases.
*   **VAHAN / SARTHI:** When an unverified plate enters the state grid, an asynchronous Celery task queries the VAHAN adapter (`/mock/vahan/{plate}`). The vehicle classification is cross-referenced with YOLOv8's visual output to flag fake/cloned number plates.
*   **eGujCop (CCTNS):** The system continuously cross-references plates against active FIRs and stolen vehicle records via an encrypted webhook API, directly feeding the React UI's Server-Sent Events (SSE) `AlertPanel`.

## 3. Storage and Data Retention Assumptions
*   **Hot Storage (1-7 Days):** Redis caches the active Threat Watchlist and the last 24 hours of ANPR hits for instantaneous grid tracking.
*   **Warm Storage (7-30 Days):** PostgreSQL cluster retains JSON metadata and coordinate tracks of all vehicles. Bounding box thumbnails are kept on scalable SAN storage.
*   **Cold Storage (30+ Days):** Raw thumbnails are transferred to S3-compatible cheap object storage. PostgreSQL indexes are archived into TimescaleDB/Clickhouse for long-term intelligence querying.

## 4. Cybersecurity & Network Controls
*   **Air-Gapped Operation:** All communication from edge nodes to Central Command is signed via Mutual TLS (mTLS).
*   **Role-Based Access (RBAC):** UI portals require Department-Level JWTs. (e.g. Civil Supplies operators cannot view Police Threat Alerts).
*   **Zero-Trust FFmpeg:** The OpenCV capture daemon is sandboxed. Buffer-overflow vulnerabilities in RTSP parsing are isolated via protected worker threads to prevent server segfaults.
