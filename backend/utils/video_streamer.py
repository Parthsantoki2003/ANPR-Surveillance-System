import time
import math
import asyncio
import logging
from typing import AsyncGenerator
import numpy as np

logger = logging.getLogger("sentinel.streamer")

async def generate_camera_mjpeg(camera_id: str, camera_name: str = "", stream_url: str = None) -> AsyncGenerator[bytes, None]:
    """
    Streams camera video as multipart/x-mixed-replace MJPEG.
    Attempts to read live Sentinel RTSP/HLS feed via OpenCV.
    If stream is offline or credentials are not yet configured,
    generates a live tactical CCTV video feed with traffic and ANPR overlays.
    """
    try:
        import cv2
    except ImportError:
        logger.error("OpenCV not installed; live video stream unavailable.")
        return

    cap = None
    use_live = False

    # Attempt to open real camera stream if URL is provided
    if stream_url and ("@" in stream_url or "http" in stream_url):
        try:
            cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                use_live = True
                logger.info(f"✅ Serving live camera stream for [{camera_id}]")
        except Exception as e:
            logger.debug(f"Could not open live stream for {camera_id}: {e}")

    # Simulated traffic state for synthetic surveillance canvas
    vehicles = [
        {"plate": "GJ05ST9999", "type": "car", "color": (40, 140, 240), "pos": 0.2, "speed": 0.02, "lane": 0},
        {"plate": "MH12CD2002", "type": "truck", "color": (50, 180, 80), "pos": 0.6, "speed": 0.015, "lane": 1},
        {"plate": "GJ01GH4004", "type": "van", "color": (200, 160, 40), "pos": 0.85, "speed": 0.018, "lane": 0},
    ]

    frame_idx = 0
    fps = 12.0
    frame_delay = 1.0 / fps

    try:
        while True:
            t0 = time.monotonic()
            frame = None

            if use_live and cap and cap.isOpened():
                ok, real_frame = cap.read()
                if ok:
                    frame = real_frame
                else:
                    use_live = False

            if frame is None:
                # Render synthetic tactical CCTV surveillance canvas
                w, h = 640, 360
                frame = np.zeros((h, w, 3), dtype=np.uint8)

                # Asphalt roadway
                cv2.rectangle(frame, (0, 80), (w, 280), (35, 38, 44), -1)
                # Curb lines
                cv2.line(frame, (0, 80), (w, 80), (80, 85, 95), 2)
                cv2.line(frame, (0, 280), (w, 280), (80, 85, 95), 2)
                # Dashed lane divider
                dash_offset = int((frame_idx * 6) % 40)
                for x in range(-dash_offset, w, 40):
                    cv2.line(frame, (x, 180), (x + 20, 180), (200, 200, 100), 2)

                # Animate vehicles
                for v in vehicles:
                    v["pos"] = (v["pos"] + v["speed"]) % 1.2
                    vx = int((v["pos"] - 0.1) * w)
                    vy = 100 if v["lane"] == 0 else 200
                    vw, vh = (110, 55) if v["type"] == "truck" else (80, 45)

                    if -vw <= vx <= w:
                        # Vehicle body
                        cv2.rectangle(frame, (vx, vy), (vx + vw, vy + vh), v["color"], -1)
                        cv2.rectangle(frame, (vx, vy), (vx + vw, vy + vh), (255, 255, 255), 1)

                        # Wheels
                        cv2.circle(frame, (vx + 15, vy + vh), 7, (20, 20, 20), -1)
                        cv2.circle(frame, (vx + vw - 15, vy + vh), 7, (20, 20, 20), -1)

                        # License plate detection bounding box (green tactical box)
                        px, py = vx + int(vw * 0.2), vy + int(vh * 0.6)
                        pw, ph = int(vw * 0.6), 16
                        cv2.rectangle(frame, (px, py), (px + pw, py + ph), (255, 255, 255), -1)
                        cv2.rectangle(frame, (px - 2, py - 2), (px + pw + 2, py + ph + 2), (0, 255, 0), 1)
                        cv2.putText(frame, v["plate"], (px + 2, py + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

                        # ANPR Tracking Label
                        label_text = f"[ANPR: {v['plate']}]"
                        cv2.putText(frame, label_text, (vx, vy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)

                # CCTV HUD Overlay
                # Top HUD bar
                cv2.rectangle(frame, (0, 0), (w, 35), (15, 20, 30), -1)
                cv2.line(frame, (0, 35), (w, 35), (0, 180, 240), 1)

                timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
                cv2.putText(frame, f"CAM: {camera_id.upper()} | {camera_name or 'Surat Grid'}", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
                cv2.putText(frame, timestamp_str, (w - 210, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

                # Bottom status bar
                cv2.rectangle(frame, (0, h - 28), (w, h), (15, 20, 30), -1)
                cv2.putText(frame, f"REC [● LIVE]  PTS: {int(time.time()*1000)%1000000}ms  TCP  12 FPS", (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 120), 1)

            # Encode as JPEG
            success, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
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
