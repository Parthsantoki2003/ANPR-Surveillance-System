# ⏱️ Sentinel Hackathon — 5-Minute Live Judge Demo Walkthrough

A structured, timed script designed for presenting the platform to hackathon judges with zero friction.

---

## 📋 Pre-Demo Verification (2 Minutes Before Demo)
1. Ensure backend is running (`http://localhost:8000/api/health` returns `200 OK`).
2. Ensure frontend is open in your browser at `http://localhost:3000`.
3. Confirm telemetry chips in the header show `SSE Stream: ONLINE` and `Cameras: 10`.

---

## 🎬 5-Minute Presentation Script

### Minute 0:00 – 1:00 | The Problem & System Overview
**Say to Judges**:
> "Good morning/afternoon judges. Law enforcement agencies across India monitor tens of thousands of cameras across disparate legacy VMS systems. Tracking a stolen or suspect vehicle currently takes hours of manual video scrubbing.
> We built **Sentinel ANPR Grid**: an intelligent, non-disruptive surveillance overlay that connects to any camera network over RTSP and WebRTC, processes feeds with monotonic Presentation Timestamps, uses a 5-agent LangGraph supervisor, and visualizes reconstructed vehicle escape routes on an interactive GIS map."

**Show Judges**:
- Header telemetry bar with live SSE stream status.
- Dashboard tabs: GIS Map, Video Wall, Threat Alerts, Vehicle Search, Watchlist.

---

### Minute 1:00 – 2:00 | Live Video Wall & Low-Latency Feeds
**Action**: Click the **"Live Video Wall"** tab.

**Say to Judges**:
> "Here is our Live Video Wall consuming the Sentinel Camera Grid. Notice two critical engineering features:
> 1. We use **WebRTC WHEP** for sub-200 millisecond browser playback without relay servers.
> 2. For video ingestion, we strictly enforce **RTSP over TCP** and derive all time metrics from **monotonic Presentation Timestamps (PTS)** rather than wall-clock arrival times, so GOP buffer replays never produce phantom speed calculations."

**Show Judges**:
- Live camera grid across Surat (Ring Road, Majura Gate, Athwa Circle).
- Zone filter buttons (Central, South, West, East).

---

### Minute 2:00 – 3:30 | Live Watchlist Trigger & Multi-Agent Intelligence
**Action**: Click the **"Hot Watchlist"** tab, or click the **"⚡ Quick Demo Run"** button in the header.

**Say to Judges**:
> "Let's demonstrate our real-time threat intercept workflow. We'll add target vehicle **GJ05ST9999** to our hot watchlist with **HIGH** severity. This syncs into our **Redis $O(1)$ cache** in under 1 millisecond.
> Now, as the vehicle passes sequentially through cameras **cam01 $\to$ cam02 $\to$ cam03**, our **LangGraph 5-Agent Supervisor** executes:
> 1. Normalizes the license plate text.
> 2. Hits Redis in $O(1)$ to flag the watchlist target.
> 3. Normalizes vehicle classification.
> 4. Stitches the route history into PostGIS.
> 5. Computes multi-factor threat severity: on the 3rd sighting, it dynamically escalates from **HIGH** to **CRITICAL**!"

**Show Judges**:
- Click **"Threat Alerts"** tab: see the live alert card appear instantly with `🚨 [CRITICAL]` severity and the vehicle classification `(car)`.
- Point out the exact camera ID, detection timestamp, and sighting count.

---

### Minute 3:30 – 4:30 | Geospatial Route Reconstruction
**Action**: Click **"Trace Route on Map &rarr;"** directly from the alert card (or click "GIS Map View" tab).

**Say to Judges**:
> "With a single click, our operators can immediately visualize the vehicle's reconstructed trajectory.
> On this Leaflet GIS map:
> - The **Green Pin** represents the initial sighting hop at Ring Road (`cam01`).
> - The **Blue Pin** is the intermediate sighting at Majura Gate (`cam02`).
> - The **Red Pin** is the latest intercept at Athwa Gate (`cam03`).
> - The **Dashed Blue Line** connects the camera locations sequentially, giving patrol teams an instant escape route vector."

**Show Judges**:
- Click on each pin to display the popup with exact camera name, timestamp, and PTS offset.

---

### Minute 4:30 – 5:00 | Hackathon Compliance & Scaling to 80k Cameras
**Action**: Click **"CSV Report"** in the header to download `anpr_export.csv`.

**Say to Judges**:
> "To satisfy Hackathon Criterion 01, our system exports the complete timestamped sighting report with confidence scores in one click.
> For national scaling to 80,000 cameras:
> - We deploy DeepStream on edge devices (Jetson Orin) at local police stations.
> - Only 100-byte metadata is sent to central Kafka, reducing WAN bandwidth by **7500x** (from 1.5 MB/s to 0.2 KB/s per camera).
> - This makes real-time ANPR viable across all of India, even on rural 4G connections.
> Thank you, we are ready for your questions!"

---

## 🎯 Likely Judge Questions & Winning Answers

**Q1: Why did you use LangGraph instead of regular if-else conditions?**
> *Answer*: "Surveillance decision-making is multi-faceted. LangGraph gives us a durable, checkpointed state machine. If an agent or worker restarts mid-transit, state is preserved. More importantly, it allows conditional escalation—like dynamically elevating threat severity to CRITICAL when sightings occur across sensitive zones or multiple times within a tight time window."

**Q2: How does the system handle loop cuts or dropped frames in the RTSP feeds?**
> *Answer*: "Sentinel video feeds loop periodically, which causes a sudden backwards jump in Presentation Timestamps. Our client detects this discontinuity (`pts_ms < last_pts_ms - 2000`) and resets stream state without dropping the camera or crashing the route builder. Furthermore, we use exponential backoff reconnection rather than tight looping."

**Q3: Can this handle 80,000 cameras without crashing the database?**
> *Answer*: "Yes. Plate matching is decoupled into Redis $O(1)$ sets, so checking 80,000 incoming frames per second takes negligible CPU. For storage, Kafka buffers incoming events, and our PostGIS database indexes spatial coordinates using GIST trees."
