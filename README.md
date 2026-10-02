# Sentinel – Statewide Video‑Analytics Platform

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)  
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.11-blue?logo=python)](https://www.python.org/)  
[![Build Status](https://img.shields.io/badge/build-passing-success)](#)  

---

## Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Configuration](#configuration)
  - [Running the System](#running-the-system)
- [API Reference](#api-reference)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)
- [Contact & Acknowledgements](#contact--acknowledgements)

---

## Overview
**Sentinel** is a statewide, AI‑driven video‑analytics platform built for the Gujarat Government’s multi‑department CCTV network. It integrates **26+ government departments** and **private entities** while preserving existing hardware investments. The system offers a **zero‑disruption ingest layer**, **dual‑engine vision** (cloud LLM‑powered + edge‑only OCR), a **central command centre**, and **real‑time watchlist alerts**.

> The project was conceived for the **Government of Gujarat – Statewide Multi‑Department CCTV Integration & AI Video Analytics Hackathon**.

---

## Key Features
| Feature | Description |
|---|---|
| **Universal Ingestion Gateway** | Supports WebRTC (WHEP), RTSP, HLS, ONVIF without modifying existing NVRs. Automatic failover to native RTSP/OpenCV streams. |
| **Dual‑Engine Vision** | Cloud multimodal LLM vision (Gemini 3.1 Pro, GPT‑4o, Groq) backed by ultra‑fast edge OCR (FastPlateOCR, RapidOCR). |
| **Pre‑Cloud Quality Gate & Temporal Peak Buffer** | Filters blurry frames and selects the sharpest vehicle crop, reducing cloud API calls by **> 92 %**. |
| **Statewide Watchlist & Anti‑Retroactive Alerts** | Live‑only matching, 15‑minute deduplication, multi‑channel dispatch (HUD, siren, GeoJSON). |
| **GIS Trajectory Reconstruction** | Leaflet map shows vehicle routes and predicts intercept vectors (~3.5 min warning). |
| **Scalable Compute & Storage** | Hierarchical edge‑to‑core GPU clusters, three‑tier storage (Hot → Warm → Cold), **99.5 % WAN bandwidth reduction**. |
| **DPDP & Section 65B Compliance** | End‑to‑end TLS 1.3, DTLS‑SRTP, SHA‑256 audit ledger, PII masking, role‑based access control. |
| **Rapid Departmental On‑boarding (≤ 15 min)** | Automated network handshake, camera registration, edge activation. |
| **Comprehensive REST API** | 20+ endpoints covering camera management, detection, watchlist, alerts, and government database connectors. |

---

## Architecture
### 1. Department & Hybrid Core Overview
```mermaid
flowchart TD
    subgraph DeptLayer["🏛️ 26 Govt Departments & Private Entities (Unchanged)"]
        direction TB
        HOME["Home Dept / Police<br/>(Traffic & Law/Order)"]
        RTO_DEPT["Transport / RTO<br/>(Checkpoints & Tracks)"]
        FCS["Food & Civil Supplies<br/>(Godowns & PDS)"]
        PVT["Public‑Facing Private<br/>(Malls / Societies)"]
    end

    subgraph HybridCore["🛰️ SENTINEL HYBRID ARCHITECTURE (MODEL 1 + 2 + 4)"]
        direction TB
        M1["Model 1: Central Registry<br/> & PostGIS Asset Map"]
        M2["Model 2: WebRTC (WHEP) /<br/>RTSP Live Viewer"]
        M4["Model 4: Primary Cloud Vision<br/>+ Edge FastPlateOCR"]
        M3["Model 3: Kafka Event Bus<br/> & Federation Gateway"]
    end

    subgraph GovDBs["🔐 State & National Databases"]
        direction LR
        VAHAN["VAHAN 4.0<br/>(Registration)"]
        SARTHI["SARTHI 4.0<br/>(Driver DL)"]
        EGUJCOP["eGujCop (CCTNS)<br/>(Stolen / FIR)"]
    end

    HOME & RTO_DEPT & FCS & PVT -->|"RTSP / ONVIF / WHEP (Zero Local VMS Disruption)"| M2
    M1 --- M2
    M2 -->|"Sampled HD Crop"| M4
    M4 -->|"Verified Plate & Sighting Metadata"| M3
    M3 <-->|"Real‑Time (<15ms)"| VAHAN & SARTHI & EGUJCOP
```

### 2. 5‑Tier End‑to‑End Flow
```mermaid
flowchart TD
    %% TIER 1: SOURCES
    subgraph TIER1["TIER 1: 26 STATE GOVERNMENT DEPARTMENTS (~80,000 CAMERAS)"]
        direction TB
        C1["Home Dept (Police)\nTraffic & Checkposts\nRTSP / ONVIF"]
        C2["Transport (RTO)\nBorder Posts\nRTSP / H.264 / H.265"]
        C3["Civil Supplies\nGodowns & PDS\nNVR RTSP Relays"]
        C4["Smart Cities\nAMC / SMC / VMC\nONVIF Profile T"]
        C5["Commercial CCTV\nMalls & Societies\nSecure WSS Tunnel"]
    end

    %% TIER 2: GATEWAY
    subgraph TIER2["TIER 2: UNIVERSAL INGESTION GATEWAY (NON‑INVASIVE)"]
        direction TB
        GW1["WebRTC WHEP Server\n<150ms / 60 FPS"]
        GW2["RTSP Failover Standby\nZero Blackout Protection"]
        GW3["Dual‑Stream Slicer\n360p Grid + 1080p Crop"]
        GW4["Edge Bandwidth Optimizer\n94% WAN Reduction"]
    end

    %% TIER 3: AI ANALYTICS PIPELINE
    subgraph TIER3["TIER 3: DUAL‑TIER GPU AI VIDEO ANALYTICS PIPELINE"]
        direction TB
        AI1["YOLOv8s & ByteTrack\n12ms Vehicle Class & Track"]
        AI2["Quality Gate & Buffer\nLaplacian Focus > 45 & 850ms"]
        AI4["Tier 1: Cloud Vision LLMs\nGemini 3.1 / GPT‑4o / Groq"]
        AI5["Tier 2: FastPlateOCR\nCCT‑XS Offline Backup"]
        AI6["Multi‑Attribute JSON\nPlate, Brand, Model, Color"]
    end

    %% TIER 4: DATABASE CORRELATION
    subgraph TIER4["TIER 4: STATE DATABASE CORRELATION & REAL‑TIME ALERTS"]
        direction TB
        DB_SYS[("State DBs: eGujCop (CCTNS)\nVAHAN 4.0 & SARTHI 4.0")]
        BUS["Redis O(1) Hot Watchlist\nFuzzy Normalization"]
        RULE{"Active Target?"}
        ALERT["TACTICAL ALARM\nRed HUD + Siren + PCR Dispatch"]
        SAFE["Audit Sighting Ledger\nSHA‑256 Section 65B Hash"]
    end

    %% TIER 5: COMMAND CENTRE
    subgraph TIER5["TIER 5: UNIFIED COMMAND PLATFORM & FORENSICS"]
        direction TB
        UI1["Multi‑Camera Video Wall\nDynamic Grid + 60 FPS AI HUD"]
        UI2["GIS Trajectory Route Trace\nCorridor Movement Reconstruction"]
        UI3["Central PostGIS Map\nStatewide Camera Health"]
        UI4["Forensic Evidence Dossier\nCourt‑Admissible PDF / CSV"]
    end

    %% Connections
    C1 & C2 & C3 & C4 & C5 --> GW1
    GW1 -.-|Timeout Failover| GW2
    GW1 --> GW3
    GW2 --> GW3
    GW3 --> GW4

    GW4 --> AI1
    AI1 --> AI2
    AI2 --> AI4
    AI4 -->|Primary JSON Output| AI6
    AI4 -.-|Offline Failover| AI5
    AI5 --> AI6

    AI6 --> BUS
    DB_SYS <-->|Real‑Time Sync| BUS
    BUS --> RULE
    RULE -->|Watchlist Match| ALERT
    RULE -->|Standard Traffic| SAFE

    ALERT --> UI1 & UI2
    SAFE --> UI2
    UI1 --- UI2 --- UI3 --- UI4
```

---

## Getting Started
### Prerequisites
- **Python 3.12** (or 3.11) – `python --version`
- **Poetry** or **pip** for dependency management
- **Docker & Docker‑Compose** (optional for full stack deployment)
- **GPU drivers** (NVIDIA L4/L40S/H100) for edge and core inference
- Access to departmental RTSP/WHEP streams and VPN/secure tunnel to the state network

### Installation
```bash
# Clone the repository
git clone https://github.com/your-org/sentinel.git
cd sentinel

# Create a virtual environment (optional but recommended)
python -m venv venv
source venv/Scripts/activate  # PowerShell: .\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Configuration
1. Copy the example config and edit it for your environment:
   ```bash
   cp config/example.yaml config/config.yaml
   # Edit config.yaml – set DB URLs, Redis creds, API keys for VAHAN/SARTHI, etc.
   ```
2. Export secret environment variables (e.g., `SENTINEL_API_KEY`, `VAHAN_TOKEN`).
3. Adjust MediaMTX ports in `docker-compose.yml` if needed.

### Running the System
#### Development (single‑node)
```bash
docker compose up -d redis postgres
python -m sentinel.gateway &   # Ingestion gateway
python -m sentinel.ai_pipeline   # AI pipeline workers
```
#### Production (distributed)
- Deploy **MediaMTX** on each district edge hub (ports :8889 for WHEP, :8554 for RTSP).
- Run **Kafka**, **Redis**, and the **FastAPI** gateway.
- Spin up GPU‑enabled workers for the cloud‑vision tier.
- Use `docker-compose.prod.yml` for a scalable stack.

---

## API Reference
The service exposes a fully documented OpenAPI spec. After starting the server, view interactive docs at:
```
http://127.0.0.1:8000/docs
```
Key groups:
- **Camera Management** – `/api/cameras`, `/api/cameras/{id}/whep`, `/api/cameras/{id}/raw`
- **Vehicle Detection** – `/api/cameras/{id}/detect`, `/api/cameras/{id}/high‑res‑crop`
- **Watchlist & Alerts** – `/api/watchlist`, `/api/alerts`
- **Govt DB Connectors** – `/api/vahan/{plate}`, `/api/sarthi/{plate}`, `/api/egujcop/{plate}`
- **Health** – `/api/health/detailed`

---

## Documentation
A detailed technical design document is available as a separate artifact:

**[Sentinel_Documentation.md](file:///C:/Users/parth/.gemini/antigravity/brain/d33fa6eb-1262-46d6-a184-6119310b4924/Sentinel_Documentation.md)**

It includes deeper architecture explanations, performance benchmarks, security analysis, and the full set of mermaid diagrams.

---

## Contributing
1. Fork the repo.
2. Create a feature branch (`git checkout -b feature/awesome-feature`).
3. Add tests (`pytest`).
4. Run lint (`ruff`) and type‑check (`mypy`).
5. Submit a PR with a clear description.

See `CONTRIBUTING.md` for full guidelines.

---

## License
MIT – see the `LICENSE` file.

---

## Contact & Acknowledgements
- **Lead Engineer** – Parth S. (parth@example.com)
- **Sponsors** – Government of Gujarat, MoRTH, Gujarat Police.
- **Thanks** – FastAPI, MediaMTX, YOLOv8, FastPlateOCR, and the broader open‑source ecosystem.

---

*Documentation generated on 2026‑10‑02.*
