# SENTINEL: Automated Number Plate Recognition (ANPR) Surveillance Engine

[![YOLOv8](https://img.shields.io/badge/Computer%20Vision-YOLOv8-00FFFF?style=flat-square&logo=yolo&logoColor=black)](https://ultralytics.com/)
[![NVIDIA DeepStream](https://img.shields.io/badge/Inference-NVIDIA%20DeepStream-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/deepstream-sdk)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%20%7C%20Vite-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Deployment-Docker%20Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)

A real-time edge video surveillance command center engineered for automated license plate detection, vehicle tracking, optical character recognition (OCR), and GIS surveillance mapping.

---

## 🏛️ High-Level Architecture

`mermaid
graph LR
    RTSP["CCTV / RTSP Video Feeds"] --> DeepStream["NVIDIA DeepStream Pipeline"]
    DeepStream -->|"Vehicle & Plate BBoxes"| YOLO["YOLOv8 Plate Detector"]
    YOLO --> OCR["Optical Character Recognition Engine"]
    OCR --> Backend["FastAPI Video Streamer & Telemetry"]
    Backend --> Broker["Kafka Event Bus / Redis Cache"]
    Backend -->|"WebSocket / Video Stream"| Dashboard["React GIS Command Center"]
`

---

## ✨ System Features

* **High-Throughput Edge Pipeline:** Optimized inference with NVIDIA DeepStream and TensorRT.
* **Multi-Camera Command Wall:** Concurrent video feeds with live bounding-box overlays.
* **GIS Map Integration:** Live vehicle detection geo-tagging on interactive GIS map surfaces.
* **Automated Watchlist Alerts:** Instant alerts triggered on stolen, flagged, or unregistered vehicle detections.
* **Historical Vehicle Search:** Query vehicle passage events by plate number, timestamp, or camera node.

---

## 🚀 Quickstart Guide

### Prerequisites
* NVIDIA GPU with CUDA drivers (optional for CPU fallback mode)
* Docker & Docker Compose or Python 3.10+

### Local Launch via Scripts
`ash
# Windows one-click local launcher:
.\start_local.bat

# Docker Compose:
docker-compose up --build
`
Access the Command Center at http://localhost:3000.

---

## 👨‍💻 Author

**Parth Santoki**
* GitHub: [@Parthsantoki2003](https://github.com/Parthsantoki2003)
* Email: [parthsantoki5834@gmail.com](mailto:parthsantoki5834@gmail.com)