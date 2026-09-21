# ⚡ Sentinel Edge Processing Architecture (Bonus B2)

Deploying AI-accelerated Automatic Number Plate Recognition (ANPR) at the network edge allows nationwide scaling across 80,000+ cameras while drastically reducing WAN bandwidth and operating costs.

---

## 🎯 The Bandwidth Problem in Centralized Surveillance

Traditional surveillance streams raw video from every camera over cellular (4G/5G) or WAN connections to a central datacenter:

* **1 Camera (1080p H.264 @ 30 FPS)**: $\approx 1.5\text{ MB/s}$ ($12\text{ Mbps}$)
* **100 Cameras**: $\approx 150\text{ MB/s}$ ($1.2\text{ Gbps}$)
* **80,000 Cameras**: $\approx 120\text{ GB/s}$ ($960\text{ Gbps}$) — **Impossible over rural telecommunications infrastructure.**

---

## 💡 The Sentinel Federated Edge Solution

By deploying an **NVIDIA Jetson Orin** (or Jetson Nano) appliance at local police stations, highway toll booths, or street intersections:

1. **Local Video Capture**: Camera feeds are decoded over local LAN (RTSP over TCP).
2. **On-Device Inference**: TensorRT YOLOv9 + PaddleOCR runs locally on the Jetson GPU in $<15\text{ ms}$.
3. **Metadata-Only Transmission**: Only structured JSON detections (license plate, timestamp, confidence, vehicle type) are transmitted over WAN to the central Kafka cluster:

```json
{
  "camera_id": "cam01",
  "plate_number": "GJ05ST9999",
  "confidence": 0.97,
  "vehicle_type": "car",
  "pts_ms": 105000,
  "timestamp": "2026-09-21T16:30:34Z"
}
```

### 📊 Bandwidth Reduction Calculation

$$\text{Raw Video Stream} \approx 1,500,000\text{ bytes/sec per camera}$$
$$\text{Edge ANPR Metadata (1 detection/sec)} \approx 200\text{ bytes/sec per camera}$$
$$\text{Bandwidth Reduction} = \frac{1,500,000}{200} = \mathbf{7500\times\text{ Reduction!}}$$

This enables high-speed vehicle tracking in remote rural regions, border checkpoints, and highway junctions using standard 4G SIM connections!

---

## 🚀 Edge Container Deployment

### Running DeepStream on Jetson Edge Node:
```bash
docker run -d --restart always \
  --runtime nvidia \
  --network host \
  -e KAFKA_BOOTSTRAP_SERVERS="central.sentinel.gov.in:9092" \
  -e RTSP_TRANSPORT="tcp" \
  -e CAMERA_ID="cam01-surat-toll" \
  -v /opt/sentinel/configs:/configs \
  nvcr.io/nvidia/deepstream-l4t:7.0-samples-multiarch \
  deepstream-app -c /configs/deepstream_config.txt
```

---

## 🛡️ Edge Node Failure Resilience

* **Local Disk Spooling**: If cellular/WAN connection drops, edge workers buffer plate sightings locally on an NVMe SSD.
* **Automatic Catch-Up**: When connection resumes, queued events flush to central Kafka in chronological sequence preserving monotonic PTS timing.
* **Zero Lost Interceptions**: Hot watchlists are cached locally on edge nodes for instant on-site alarm triggering even during complete WAN blackouts.
