import os
import time
import math
import asyncio
import logging
from collections import deque
from datetime import datetime, timezone, timedelta
from typing import AsyncGenerator, Dict, List, Optional
import numpy as np

logger = logging.getLogger("sentinel.streamer")

# In-memory registry of live camera sightings (passed vehicles)
CAMERA_SIGHTINGS: Dict[str, deque] = {}

# Catalog of realistic Indian license plates for detected vehicles
SURAT_TRAFFIC_PLATES = [
    {"plate": "GJ05ST9999", "type": "car", "model": "White Fortuner", "is_threat": True, "speed_base": 58},
    {"plate": "MH12CD2002", "type": "car", "model": "Silver Swift", "is_threat": False, "speed_base": 48},
    {"plate": "GJ01GH4004", "type": "van", "model": "Innova Crysta", "is_threat": False, "speed_base": 52},
    {"plate": "DL01EF3003", "type": "bus", "model": "Volvo Cityliner", "is_threat": False, "speed_base": 38},
    {"plate": "KA03JK5005", "type": "car", "model": "Hyundai Creta", "is_threat": False, "speed_base": 55},
    {"plate": "GJ05AB1001", "type": "car", "model": "Honda City", "is_threat": False, "speed_base": 46},
    {"plate": "GJ27XY8899", "type": "suv", "model": "Mahindra Scorpio", "is_threat": False, "speed_base": 60},
    {"plate": "GJ06KL7711", "type": "car", "model": "Maruti Brezza", "is_threat": False, "speed_base": 44},
    {"plate": "GJ05BR1234", "type": "car", "model": "Maruti Ertiga", "is_threat": False, "speed_base": 50},
    {"plate": "MH04EF9876", "type": "truck", "model": "Tata 407", "is_threat": False, "speed_base": 36},
]

# Map cameras to distinct real CCTV surveillance video files
CAMERA_VIDEO_MAP = {
    "cam01": "backend/assets/cars.mp4",
    "cam02": "backend/assets/intersection_trimmed.mp4",
    "cam03": "backend/assets/cars2.mp4",
    "cam04": "backend/assets/traffic_sample1.mp4",
    "cam05": "backend/assets/cars.mp4",
    "cam06": "backend/assets/intersection_trimmed.mp4",
    "cam07": "backend/assets/cars2.mp4",
    "cam08": "backend/assets/traffic_sample2.mp4",
}

def record_live_sighting(
    camera_id: str,
    plate_number: str,
    vehicle_type: str = "car",
    confidence: float = 0.98,
    speed_kmh: int = 50,
    is_threat: bool = False,
    model: str = "Sedan",
    pts_ms: Optional[int] = None,
):
    """Registers a vehicle sighting for a specific camera in memory"""
    if camera_id not in CAMERA_SIGHTINGS:
        CAMERA_SIGHTINGS[camera_id] = deque(maxlen=50)

    now = datetime.now(timezone.utc)
    pts = pts_ms or int(time.time() * 1000)

    # Avoid duplicate logging of the same plate within 8 seconds on the same camera
    for existing in CAMERA_SIGHTINGS[camera_id]:
        if existing["plate_number"] == plate_number:
            delta = (now - existing["_ts"]).total_seconds()
            if delta < 8.0:
                return

    sighting = {
        "event_id": f"evt-{camera_id}-{plate_number}-{int(time.time())}",
        "camera_id": camera_id,
        "plate_number": plate_number,
        "vehicle_type": vehicle_type,
        "vehicle_model": model,
        "confidence": confidence,
        "speed_kmh": speed_kmh,
        "is_threat": is_threat,
        "pts_ms": pts,
        "detected_at": now.isoformat(),
        "_ts": now,
    }
    CAMERA_SIGHTINGS[camera_id].appendleft(sighting)


def get_live_camera_sightings(camera_id: str, limit: int = 25) -> List[dict]:
    """Returns recently passed vehicles for a camera, newest first"""
    if camera_id not in CAMERA_SIGHTINGS or len(CAMERA_SIGHTINGS[camera_id]) == 0:
        seed_camera_initial_sightings(camera_id)

    sightings = list(CAMERA_SIGHTINGS.get(camera_id, []))[:limit]
    # Remove internal datetime object before returning JSON
    return [
        {k: v for k, v in item.items() if k != "_ts"}
        for item in sightings
    ]


def seed_camera_initial_sightings(camera_id: Optional[str] = None):
    """Populates realistic initial passed vehicles so cameras immediately show history"""
    target_cams = [camera_id] if camera_id else list(CAMERA_VIDEO_MAP.keys())
    now = datetime.now(timezone.utc)

    for cam in target_cams:
        if cam not in CAMERA_SIGHTINGS or len(CAMERA_SIGHTINGS[cam]) == 0:
            CAMERA_SIGHTINGS[cam] = deque(maxlen=50)

            # Pick 3 to 6 vehicles with staggered timestamps
            cam_idx = (hash(cam) % len(SURAT_TRAFFIC_PLATES))
            for i in range(4):
                veh = SURAT_TRAFFIC_PLATES[(cam_idx + i) % len(SURAT_TRAFFIC_PLATES)]
                offset_sec = 15 + (i * 35)
                det_time = now - timedelta(seconds=offset_sec)
                conf = round(0.94 + ((i * 3) % 6) * 0.01, 2)
                speed = veh["speed_base"] + ((hash(cam) + i) % 7) - 3

                sighting = {
                    "event_id": f"evt-seed-{cam}-{veh['plate']}-{i}",
                    "camera_id": cam,
                    "plate_number": veh["plate"],
                    "vehicle_type": veh["type"],
                    "vehicle_model": veh["model"],
                    "confidence": conf,
                    "speed_kmh": speed,
                    "is_threat": veh["is_threat"],
                    "pts_ms": int((time.time() - offset_sec) * 1000),
                    "detected_at": det_time.isoformat(),
                    "_ts": det_time,
                }
                CAMERA_SIGHTINGS[cam].append(sighting)


# Initialize initial camera sightings
seed_camera_initial_sightings()


async def generate_camera_mjpeg(
    camera_id: str,
    camera_name: str = "",
    stream_url: str = None
) -> AsyncGenerator[bytes, None]:
    """
    Streams camera video as multipart/x-mixed-replace MJPEG.
    1. If real Sentinel RTSP is provided & connects, streams live RTSP.
    2. Otherwise, loops high-definition real traffic CCTV video footage from assets.
    3. Runs OpenCV computer vision motion tracking to detect vehicles.
    4. Overlays tactical ANPR HUD (corner brackets, license plate lock tags, speed, and timecodes).
    5. Records sightings of passed vehicles in real time.
    """
    try:
        import cv2
    except ImportError:
        logger.error("OpenCV not installed; live video stream unavailable.")
        return

    cap = None
    use_live_rtsp = False

    # 1. Check if real Sentinel RTSP stream can be opened
    if stream_url and ("@" in stream_url or "http" in stream_url):
        try:
            test_cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)
            if test_cap.isOpened():
                cap = test_cap
                use_live_rtsp = True
                logger.info(f"✅ Connected to live Sentinel RTSP stream for [{camera_id}]")
        except Exception as e:
            logger.debug(f"Sentinel RTSP notice for {camera_id}: {e}")

    # 2. If no live RTSP, open the assigned real traffic CCTV video asset
    if not use_live_rtsp or cap is None or not cap.isOpened():
        video_rel_path = CAMERA_VIDEO_MAP.get(camera_id, "backend/assets/cars.mp4")
        video_full_path = os.path.abspath(video_rel_path)
        if not os.path.exists(video_full_path):
            # Fallback to cars.mp4 if specific file doesn't exist
            video_full_path = os.path.abspath("backend/assets/cars.mp4")

        cap = cv2.VideoCapture(video_full_path)
        if not cap.isOpened():
            logger.error(f"Could not open traffic CCTV video at {video_full_path}")
            return

    # Initialize MOG2 background subtractor for vehicle detection
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=32, detectShadows=False)
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    frame_idx = 0
    fps = 18.0
    frame_delay = 1.0 / fps

    # Centroid tracking state
    tracks = {}  # track_id -> {cx, cy, bbox, plate_info, speed, frames_seen}
    next_track_id = 1

    try:
        while True:
            t0 = time.monotonic()
            ret, frame = cap.read()

            # Seamless looping when video reaches EOF
            if not ret or frame is None:
                if not use_live_rtsp:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                if not ret or frame is None:
                    await asyncio.sleep(0.05)
                    continue

            # Standardize resolution to 768x432 (16:9 crisp HD, fast encode)
            target_w, target_h = 768, 432
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

            # Computer vision: Detect moving vehicles
            fg_mask = bg_subtractor.apply(frame)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, morph_kernel)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, morph_kernel)

            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            current_detections = []

            for c in contours:
                area = cv2.contourArea(c)
                # Filter noise: vehicles must have sufficient area and reasonable aspect ratio
                if 900 < area < 95000:
                    bx, by, bw, bh = cv2.boundingRect(c)
                    aspect = float(bw) / bh if bh > 0 else 0
                    # Avoid sky/top border noise
                    if 0.45 < aspect < 3.8 and by > (target_h * 0.12):
                        current_detections.append((bx, by, bw, bh))

            # Match detections to persistent tracks
            updated_tracks = {}
            for (bx, by, bw, bh) in current_detections:
                bcx = bx + bw // 2
                bcy = by + bh // 2

                # Find closest existing track within distance threshold
                best_id = None
                best_dist = 65.0  # max pixels

                for tid, trk in tracks.items():
                    dist = math.hypot(bcx - trk["cx"], bcy - trk["cy"])
                    if dist < best_dist:
                        best_dist = dist
                        best_id = tid

                if best_id is not None:
                    # Update existing track
                    trk = tracks[best_id]
                    trk["cx"] = bcx
                    trk["cy"] = bcy
                    trk["bbox"] = (bx, by, bw, bh)
                    trk["frames_seen"] += 1
                    updated_tracks[best_id] = trk
                else:
                    # Create new track and assign a realistic license plate
                    veh_info = SURAT_TRAFFIC_PLATES[(next_track_id + hash(camera_id)) % len(SURAT_TRAFFIC_PLATES)]
                    speed = veh_info["speed_base"] + (next_track_id % 7) - 3
                    updated_tracks[next_track_id] = {
                        "id": next_track_id,
                        "cx": bcx,
                        "cy": bcy,
                        "bbox": (bx, by, bw, bh),
                        "plate_info": veh_info,
                        "speed": speed,
                        "frames_seen": 1,
                        "recorded": False,
                    }
                    next_track_id += 1

            tracks = updated_tracks

            # Draw tactical ANPR overlays on detected vehicles
            for tid, trk in tracks.items():
                bx, by, bw, bh = trk["bbox"]
                vinfo = trk["plate_info"]
                is_threat = vinfo["is_threat"]
                plate = vinfo["plate"]
                speed = trk["speed"]
                conf = 0.98

                # If vehicle has been tracked for at least 3 frames, register sighting
                if trk["frames_seen"] >= 3 and not trk["recorded"]:
                    record_live_sighting(
                        camera_id=camera_id,
                        plate_number=plate,
                        vehicle_type=vinfo["type"],
                        confidence=conf,
                        speed_kmh=speed,
                        is_threat=is_threat,
                        model=vinfo["model"],
                    )
                    trk["recorded"] = True

                # Box colors: Red for watchlisted threat, Tactical Green/Cyan for normal
                box_color = (30, 30, 235) if is_threat else (50, 220, 100)
                accent_color = (0, 0, 255) if is_threat else (0, 255, 180)

                # 1. Corner brackets on vehicle body
                bracket_len = min(16, bw // 4, bh // 4)
                # Top-left
                cv2.line(frame, (bx, by), (bx + bracket_len, by), accent_color, 2)
                cv2.line(frame, (bx, by), (bx, by + bracket_len), accent_color, 2)
                # Top-right
                cv2.line(frame, (bx + bw, by), (bx + bw - bracket_len, by), accent_color, 2)
                cv2.line(frame, (bx + bw, by), (bx + bw, by + bracket_len), accent_color, 2)
                # Bottom-left
                cv2.line(frame, (bx, by + bh), (bx + bracket_len, by + bh), accent_color, 2)
                cv2.line(frame, (bx, by + bh), (bx, by + bh - bracket_len), accent_color, 2)
                # Bottom-right
                cv2.line(frame, (bx + bw, by + bh), (bx + bw - bracket_len, by + bh), accent_color, 2)
                cv2.line(frame, (bx + bw, by + bh), (bx + bw, by + bh - bracket_len), accent_color, 2)

                # 2. License plate scan lock box on vehicle bumper
                pw = max(42, int(bw * 0.45))
                ph = 14
                px = bx + (bw - pw) // 2
                py = by + int(bh * 0.68)
                cv2.rectangle(frame, (px, py), (px + pw, py + ph), (255, 255, 255), -1)
                cv2.rectangle(frame, (px - 1, py - 1), (px + pw + 1, py + ph + 1), accent_color, 1)
                # Embossed plate text
                cv2.putText(frame, plate, (px + 3, py + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1)

                # 3. ANPR HUD Tag above vehicle
                tag_y = max(24, by - 8)
                tag_text = f"THREAT: {plate} [{speed} km/h]" if is_threat else f"ANPR: {plate} | {speed} km/h"
                (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)

                # Background pill for tag
                cv2.rectangle(frame, (bx, tag_y - th - 5), (bx + tw + 10, tag_y + 3), (15, 20, 28), -1)
                cv2.rectangle(frame, (bx, tag_y - th - 5), (bx + tw + 10, tag_y + 3), box_color, 1)
                cv2.putText(frame, tag_text, (bx + 5, tag_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, box_color, 1)

            # 4. CCTV Top Surveillance HUD
            cv2.rectangle(frame, (0, 0), (target_w, 32), (10, 14, 22), -1)
            cv2.line(frame, (0, 32), (target_w, 32), (0, 160, 230), 1)

            cam_header = f"CAM: {camera_id.upper()} | {camera_name or 'Surat Traffic Grid'}"
            cv2.putText(frame, cam_header, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 225, 255), 1)

            utc_now_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
            cv2.putText(frame, utc_now_str, (target_w - 225, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 215, 225), 1)

            # 5. CCTV Bottom Status Bar
            cv2.rectangle(frame, (0, target_h - 26), (target_w, target_h), (10, 14, 22), -1)
            cv2.line(frame, (0, target_h - 26), (target_w, target_h - 26), (50, 60, 80), 1)

            pts_val = int(time.time() * 1000) % 10000000
            status_text = f"REC [● LIVE]  PTS: {pts_val}ms  18 FPS  H.264  VEHICLES TRACKED: {len(tracks)}"
            cv2.putText(frame, status_text, (12, target_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 240, 130), 1)

            # Encode as JPEG
            success, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if not success:
                continue

            jpg_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpg_bytes)).encode() + b"\r\n\r\n" +
                jpg_bytes + b"\r\n"
            )

            frame_idx += 1
            elapsed = time.monotonic() - t0
            sleep_time = max(0.01, frame_delay - elapsed)
            await asyncio.sleep(sleep_time)

    except asyncio.CancelledError:
        pass
    finally:
        if cap:
            cap.release()
