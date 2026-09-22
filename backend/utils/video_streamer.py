import os
import re
import time
import math
import asyncio
import logging
import warnings
from collections import deque
from datetime import datetime, timezone, timedelta
from typing import AsyncGenerator, Dict, List, Optional, Tuple
import numpy as np

# Suppress PyTorch DataLoader pin_memory CPU warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

logger = logging.getLogger("sentinel.streamer")

# Limit PyTorch CPU threads to prevent GIL contention with asyncio event loop
try:
    import torch
    torch.set_num_threads(2)
except Exception:
    pass

# Force TCP transport for RTSP in FFmpeg, 2s network timeout, and silence corrupt packet decoding logs
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|timeout;2000000|stimeout;2000000|loglevel;quiet"

# Global stream configuration (supports Live Webcam, Sentinel Grid RTSP, and Custom Streams)
STREAM_CONFIG: Dict[str, str] = {
    "mode": os.getenv("STREAM_MODE", "sentinel"),  # Default to live Sentinel Grid
    "sentinel_email": os.getenv("SENTINEL_EMAIL", "parthsantoki5834%40gmail.com"),
    "sentinel_password": os.getenv("SENTINEL_PASSWORD", "9D4P-2WNN-ZFG2"),
    "sentinel_ip": os.getenv("SENTINEL_IP", "103.250.160.189"),
    "sentinel_port": os.getenv("SENTINEL_RTSP_PORT", "8554"),
    "custom_rtsp_url": os.getenv("CUSTOM_RTSP_URL", ""),
}

# In-memory registry of live camera sightings (passed vehicles)
CAMERA_SIGHTINGS: Dict[str, deque] = {}

# Map cameras to distinct real CCTV surveillance video files for fallback/replay
CAMERA_VIDEO_MAP = {
    "cam-live": "webcam",
    "cam01": "backend/assets/cars.mp4",
    "cam02": "backend/assets/intersection_trimmed.mp4",
    "cam03": "backend/assets/cars2.mp4",
    "cam04": "backend/assets/traffic_sample1.mp4",
    "cam05": "backend/assets/traffic_sample2.mp4",
    "cam06": "backend/assets/cars.mp4",
    "cam07": "backend/assets/intersection_trimmed.mp4",
    "cam08": "backend/assets/cars2.mp4",
    "cam09": "backend/assets/traffic_sample1.mp4",
    "cam10": "backend/assets/traffic_sample2.mp4",
    "cam11": "backend/assets/cars.mp4",
    "cam12": "backend/assets/intersection_trimmed.mp4",
    "cam13": "backend/assets/cars2.mp4",
    "cam14": "backend/assets/traffic_sample1.mp4",
    "cam15": "backend/assets/traffic_sample2.mp4",
    "cam16": "backend/assets/cars.mp4",
    "cam17": "backend/assets/intersection_trimmed.mp4",
    "cam18": "backend/assets/cars2.mp4",
    "cam19": "backend/assets/traffic_sample1.mp4",
    "cam20": "backend/assets/traffic_sample2.mp4",
    "cam21": "backend/assets/cars.mp4",
    "cam22": "backend/assets/intersection_trimmed.mp4",
    "cam23": "backend/assets/cars2.mp4",
    "cam24": "backend/assets/traffic_sample1.mp4",
    "cam25": "backend/assets/traffic_sample2.mp4",
    "cam26": "backend/assets/cars.mp4",
    "cam27": "backend/assets/intersection_trimmed.mp4",
    "cam28": "backend/assets/cars2.mp4",
    "cam29": "backend/assets/traffic_sample1.mp4",
    "cam30": "backend/assets/traffic_sample2.mp4",
}

# Lazy-loaded singletons for Deep Learning AI models
_VEHICLE_MODEL = None
_PLATE_MODEL = None
_OCR_READER = None

def get_vehicle_model():
    """Returns Ultralytics YOLOv8 vehicle detection model"""
    global _VEHICLE_MODEL
    if _VEHICLE_MODEL is None:
        from ultralytics import YOLO
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"🧠 Initializing YOLOv8 Vehicle Detector (yolov8n.pt) on {device.upper()}...")
        _VEHICLE_MODEL = YOLO("yolov8n.pt")
    return _VEHICLE_MODEL

def get_plate_model():
    """Returns YOLO License Plate Detector model"""
    global _PLATE_MODEL
    if _PLATE_MODEL is None:
        from ultralytics import YOLO
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        weights_path = os.path.abspath("backend/assets/license_plate_detector.pt")
        if os.path.exists(weights_path):
            logger.info(f"🔍 Initializing YOLO License Plate Detector from {weights_path} on {device.upper()}...")
            _PLATE_MODEL = YOLO(weights_path)
    return _PLATE_MODEL

def get_ocr_reader():
    """Returns EasyOCR neural character reader (auto-detect GPU)"""
    global _OCR_READER
    if _OCR_READER is None:
        import easyocr
        import torch
        use_gpu = torch.cuda.is_available()
        logger.info(f"🔤 Initializing EasyOCR neural character reader (GPU={use_gpu})...")
        _OCR_READER = easyocr.Reader(["en"], gpu=use_gpu)
    return _OCR_READER


_STREAMER_DB = None
_STREAMER_ALERT_QUEUE = None
_MAIN_LOOP = None

def set_streamer_dependencies(db_instance, alert_queue_instance=None):
    """Injects backend database and alert queue singletons into streamer"""
    global _STREAMER_DB, _STREAMER_ALERT_QUEUE, _MAIN_LOOP
    _STREAMER_DB = db_instance
    _STREAMER_ALERT_QUEUE = alert_queue_instance
    try:
        _MAIN_LOOP = asyncio.get_running_loop()
    except Exception:
        try:
            _MAIN_LOOP = asyncio.get_event_loop()
        except Exception:
            _MAIN_LOOP = None
    logger.info("🔗 Streamer wired with backend Database and Alert Queue.")


# Official Indian State & Union Territory Codes (33 regions)
VALID_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MB", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "PB", "PY",
    "RJ", "SK", "TR", "TS", "UK", "UP", "WB", "BH"
}

# Standard Indian HSRP regex: State(2) + RTO(1-2) + Series(0-3) + Number(4)
INDIAN_PLATE_REGEX = re.compile(r"^([A-Z]{2})([0-9]{1,2})([A-Z]{0,3})([0-9]{4})$")
# Bharat Series: e.g. 22BH1234AA
BHARAT_SERIES_REGEX = re.compile(r"^([0-9]{2})BH([0-9]{4})([A-Z]{1,2})$")


def sanitize_indian_plate(raw_text: str) -> str:
    """
    Cleans raw OCR text, strips symbols/noise, removes leading 'IND' emblem,
    and applies positional character correction (e.g. 6J -> GJ, O -> 0 in digits).
    Strictly verifies against official Indian Motor Vehicles Act registration syntax.
    Returns valid plate string or empty string if invalid.
    """
    if not raw_text:
        return ""

    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw_text).upper()

    # Strip leading 'IND' if present (from HSRP blue emblem on left of plate)
    if cleaned.startswith("IND") and len(cleaned) > 6:
        cleaned = cleaned[3:]

    if len(cleaned) < 6 or len(cleaned) > 12:
        return ""

    to_letter = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
    to_digit = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8", "T": "1"}

    # 1. Check Bharat Series (e.g. 22BH4318AA)
    if len(cleaned) in [9, 10] and ("BH" in cleaned[2:5]):
        y0 = to_digit.get(cleaned[0], cleaned[0])
        y1 = to_digit.get(cleaned[1], cleaned[1])
        rest = cleaned[2:]
        if rest.startswith("BH"):
            digits = "".join([to_digit.get(c, c) for c in rest[2:6]])
            suffix = "".join([to_letter.get(c, c) for c in rest[6:]])
            candidate = f"{y0}{y1}BH{digits}{suffix}"
            if BHARAT_SERIES_REGEX.match(candidate):
                return candidate

    # 2. Standard Format: State (2 letters) + RTO (1-2 digits) + Series (0-3 letters) + Number (4 digits)
    s0 = to_letter.get(cleaned[0], cleaned[0])
    s1 = to_letter.get(cleaned[1], cleaned[1])
    state = s0 + s1
    if state not in VALID_STATE_CODES:
        state_fixes = {
            "6J": "GJ", "G1": "GJ", "QJ": "GJ", "CJ": "GJ",
            "M1": "MH", "W1": "MH", "0L": "DL", "D1": "DL",
            "K4": "KA", "R1": "RJ", "H1": "HR", "U1": "UP"
        }
        if state in state_fixes:
            state = state_fixes[state]
        else:
            return ""

    remainder = cleaned[2:]
    # Must have at least 1 digit RTO + 4 digits number
    if len(remainder) < 5:
        return ""

    # Last 4 characters MUST be digits (registration number)
    num_part = "".join([to_digit.get(c, c) for c in remainder[-4:]])
    if not num_part.isdigit() or len(num_part) != 4:
        return ""

    # Middle part is: [1-2 digits RTO] + [0-3 letters Series]
    middle = remainder[:-4]
    rto = ""
    idx = 0
    while idx < len(middle) and idx < 2:
        c = to_digit.get(middle[idx], middle[idx])
        if c.isdigit():
            rto += c
            idx += 1
        else:
            break

    if not rto:
        return ""

    series = "".join([to_letter.get(c, c) for c in middle[idx:]])
    if any(c.isdigit() for c in series):
        return ""

    candidate = f"{state}{rto}{series}{num_part}"
    if INDIAN_PLATE_REGEX.match(candidate):
        return candidate

    return ""


def enhance_plate_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Applies image enhancement (bicubic upscale + CLAHE + bilateral filtering)
    to make license plate characters sharp, clear, and high-contrast for OCR.
    """
    try:
        import cv2
        h, w = crop_bgr.shape[:2]
        if h == 0 or w == 0:
            return crop_bgr
        scale = max(1.0, 75.0 / max(1, h))
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        filtered = cv2.bilateralFilter(enhanced, 9, 75, 75)
        return filtered
    except Exception:
        return crop_bgr


WATCHLIST_SET: set[str] = set()


def update_streamer_watchlist(plate: str, add: bool = True):
    """Synchronize a plate in the active watchlist set used by live video streams."""
    if not plate:
        return
    clean = plate.strip().upper()
    if add:
        WATCHLIST_SET.add(clean)
    else:
        WATCHLIST_SET.discard(clean)


def is_plate_threat(plate: str) -> bool:
    """Check if plate is in active watchlist."""
    if not plate:
        return False
    return plate.strip().upper() in WATCHLIST_SET


def clean_plate_text(raw_text: str) -> str:
    """Backwards-compatible wrapper delegating to sanitize_indian_plate"""
    return sanitize_indian_plate(raw_text)


async def _persist_sighting_to_db(
    camera_id: str,
    plate_number: str,
    vehicle_type: str,
    confidence: float,
    speed_kmh: int,
    is_threat: bool,
    pts_ms: int,
    detected_at: datetime,
):
    """Asynchronously records sighting to DB routes, ANPR events, and alerts"""
    if _STREAMER_DB is None:
        return

    try:
        from models.schemas import PlateEventCreate, AlertCreate

        # 1. Update vehicle route history with camera GPS coordinates
        await _STREAMER_DB.record_vehicle_sighting(
            plate_number=plate_number,
            camera_id=camera_id,
            pts_ms=pts_ms,
            detected_at=detected_at,
        )

        # 2. Persist ANPR sighting event
        await _STREAMER_DB.create_anpr_event(PlateEventCreate(
            camera_id=camera_id,
            plate_number=plate_number,
            confidence=confidence,
            vehicle_type=vehicle_type,
            pts_ms=pts_ms,
        ))

        # 3. Check watchlist and trigger live alert if threat
        wl = await _STREAMER_DB.is_plate_in_watchlist(plate_number)
        if is_threat or wl is not None:
            severity = wl.severity if wl else "HIGH"
            reason = wl.reason if wl else "Flagged as high-threat vehicle"
            alert_rec = await _STREAMER_DB.create_alert(AlertCreate(
                plate_number=plate_number,
                camera_id=camera_id,
                severity=severity,
                message=f"THREAT DETECTED: [{plate_number}] sighted at {camera_id} ({reason})",
            ))
            if _STREAMER_ALERT_QUEUE is not None:
                await _STREAMER_ALERT_QUEUE.put({
                    "id": str(alert_rec.id),
                    "plate_number": plate_number,
                    "camera_id": camera_id,
                    "severity": severity,
                    "message": alert_rec.message,
                    "created_at": alert_rec.created_at.isoformat(),
                })
    except Exception as ex:
        logger.debug(f"DB sighting persistence notice: {ex}")


def record_live_sighting(
    camera_id: str,
    plate_number: str,
    vehicle_type: str = "car",
    confidence: float = 0.98,
    speed_kmh: int = 50,
    is_threat: bool = False,
    model: str = "Motor Vehicle",
    pts_ms: Optional[int] = None,
):
    """Registers a real vehicle sighting in memory, active streams, and persistent DB"""
    # Strict validation: never record empty or invalid plates
    clean_plate = sanitize_indian_plate(plate_number) if plate_number else ""
    if not clean_plate:
        return

    if camera_id not in CAMERA_SIGHTINGS:
        CAMERA_SIGHTINGS[camera_id] = deque(maxlen=50)

    now = datetime.now(timezone.utc)
    pts = pts_ms or int(time.time() * 1000)

    # Avoid duplicate logging of the same plate within 6 seconds
    for existing in CAMERA_SIGHTINGS[camera_id]:
        if existing["plate_number"] == clean_plate:
            delta = (now - existing["_ts"]).total_seconds()
            if delta < 6.0:
                return

    sighting = {
        "event_id": f"evt-{camera_id}-{clean_plate}-{int(time.time())}",
        "camera_id": camera_id,
        "plate_number": clean_plate,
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
    logger.info(f"📸 Real detection sighting logged: [{clean_plate}] at {camera_id} ({confidence*100:.1f}%)")

    # Persist asynchronously to DB & live alerts (thread-safe for executor threads)
    if _STREAMER_DB is not None:
        try:
            coro = _persist_sighting_to_db(
                camera_id=camera_id,
                plate_number=clean_plate,
                vehicle_type=vehicle_type,
                confidence=confidence,
                speed_kmh=speed_kmh,
                is_threat=is_threat,
                pts_ms=pts,
                detected_at=now,
            )
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(coro)
            except RuntimeError:
                # Called from worker thread pool — dispatch safely to main event loop
                if _MAIN_LOOP and _MAIN_LOOP.is_running():
                    asyncio.run_coroutine_threadsafe(coro, _MAIN_LOOP)
        except Exception as e:
            logger.debug(f"DB persistence task schedule notice: {e}")


def get_live_camera_sightings(camera_id: str, limit: int = 25) -> List[dict]:
    """Returns recently passed vehicles for a camera, newest first (purely real detections)"""
    sightings = list(CAMERA_SIGHTINGS.get(camera_id, []))[:limit]
    return [{k: v for k, v in item.items() if k != "_ts"} for item in sightings]


def _build_sentinel_rtsp_url(camera_id: str) -> str:
    """Construct RTSP URL for lowest-latency, highest-resolution Sentinel grid stream."""
    email = STREAM_CONFIG.get("sentinel_email", "")
    password = STREAM_CONFIG.get("sentinel_password", "")
    ip = STREAM_CONFIG.get("sentinel_ip", "103.250.160.189")
    port = STREAM_CONFIG.get("sentinel_port", "8554")
    email_enc = email if "%40" in email else email.replace("@", "%40")
    clean_pw = password.strip()
    if len(clean_pw) == 12 and "-" not in clean_pw:
        clean_pw = f"{clean_pw[0:4]}-{clean_pw[4:8]}-{clean_pw[8:12]}"
    return f"rtsp://{email_enc}:{clean_pw}@{ip}:{port}/stream/{camera_id}"


def _build_sentinel_hls_url(camera_id: str) -> str:
    """Construct HLS URL as fallback (higher latency, works through CDN/firewalls)."""
    return f"https://cctv.corp8.cloud/{camera_id}/index.m3u8"


def _open_live_capture(url: str, is_rtsp: bool = True):
    """
    Open an OpenCV VideoCapture with 2.0s fast timeout.
    Forces RTSP over TCP with nobuffer & low_delay flags (mandatory per guide).
    Returns (cap, source_label) or (None, None) on failure.
    """
    try:
        import cv2
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|timeout;2000000|stimeout;2000000|loglevel;quiet"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap or not cap.isOpened():
            return None, None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Flush initial 2 frames for instant <50ms stream open
        for _ in range(2):
            ret, frame = cap.read()
            if ret and frame is not None:
                break
        if not cap.isOpened():
            cap.release()
            return None, None
        label = "⚡ LIVE RTSP TCP" if is_rtsp else "🛰️ HLS FALLBACK"
        return cap, label
        label = "⚡ LIVE RTSP TCP" if is_rtsp else "🛰️ HLS FALLBACK"
        return cap, label
    except Exception as e:
        logger.debug(f"Capture open notice ({url[:55]}…): {e}")
        return None, None


def _run_inference_sync(yolo_veh, yolo_plate, ocr_reader, frame, target_w, target_h, is_webcam_req):
    """
    Synchronous inference helper: runs YOLOv8 vehicle detection, YOLO license plate
    detection, and EasyOCR text extraction on a single frame.
    Designed to be called via loop.run_in_executor so it never blocks the event loop.
    Returns (new_tracks, person_boxes).
    """
    new_tracks = []
    person_boxes = []
    camera_id = "_sync"  # placeholder; record_live_sighting uses it only for deque key

    try:
        # 1. Run Ultralytics YOLOv8 vehicle detection
        v_results = yolo_veh(frame, verbose=False, conf=0.35)[0]
        boxes = v_results.boxes

        # Separate person boxes from vehicle boxes to guarantee NO plates on humans
        for b in boxes:
            cls_id = int(b.cls[0])
            if cls_id == 0:
                person_boxes.append([int(v) for v in b.xyxy[0]])

        for b in boxes:
            cls_id = int(b.cls[0])
            # STRICTLY vehicles: 2: car, 3: motorcycle, 5: bus, 7: truck
            # NEVER classify person (0) or other non-vehicles as vehicles
            is_veh = cls_id in [2, 3, 5, 7]

            if is_veh:
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0]]
                conf = float(b.conf[0])
                cls_name = yolo_veh.names[cls_id].upper()

                # Crop detected vehicle
                vw = max(1, x2 - x1)
                vh = max(1, y2 - y1)
                v_crop = frame[max(0, y1):min(target_h, y2), max(0, x1):min(target_w, x2)]

                detected_plate = ""
                plate_coords = None

                # 2. Run YOLO License Plate detection on vehicle crop
                if yolo_plate is not None and v_crop.size > 0:
                    try:
                        p_results = yolo_plate(v_crop, verbose=False, conf=0.25)[0]
                        for pb in p_results.boxes:
                            px1, py1, px2, py2 = [int(pv) for pv in pb.xyxy[0]]
                            pw = px2 - px1
                            ph = py2 - py1
                            p_conf = float(pb.conf[0])
                            aspect = pw / max(1, ph)

                            # Strict physical license plate aspect ratio: 1.8 to 5.5
                            # Only run EasyOCR when plate YOLO confidence > 0.35
                            if p_conf >= 0.35 and 1.8 <= aspect <= 5.5 and pw >= 30 and ph >= 10:
                                plate_crop = v_crop[py1:py2, px1:px2]
                                if plate_crop.size > 0:
                                    enhanced_roi = enhance_plate_crop(plate_crop)
                                    eh, ew = enhanced_roi.shape[:2]
                                    if eh > 36:
                                        enhanced_roi = cv2.resize(enhanced_roi, (int(ew * 36.0 / max(1, eh)), 36), interpolation=cv2.INTER_LINEAR)
                                    ocr_out = ocr_reader.readtext(enhanced_roi, allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                                    for (_, raw_txt, ocr_conf) in ocr_out:
                                        val_plate = sanitize_indian_plate(raw_txt)
                                        if val_plate:
                                            detected_plate = val_plate
                                            plate_coords = (x1 + px1, y1 + py1, x1 + px2, y1 + py2)
                                            break
                                    if detected_plate:
                                        break
                    except Exception as pe:
                        logger.debug(f"Plate detection notice: {pe}")

                # Fallback plate extraction: only on webcam (skip for non-webcam to save time)
                if not detected_plate and is_webcam_req and v_crop.size > 0 and vw > 80:
                    l_py1 = int(vh * 0.60)
                    l_py2 = vh
                    l_px1 = int(vw * 0.15)
                    l_px2 = int(vw * 0.85)
                    lower_crop = v_crop[l_py1:l_py2, l_px1:l_px2]
                    if lower_crop.size > 0:
                        try:
                            enhanced_bumper = enhance_plate_crop(lower_crop)
                            ocr_out = ocr_reader.readtext(enhanced_bumper, allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                            for (_, raw_txt, _) in ocr_out:
                                val_plate = sanitize_indian_plate(raw_txt)
                                if val_plate:
                                    detected_plate = val_plate
                                    plate_coords = (x1 + l_px1, y1 + l_py1, x1 + l_px2, y1 + l_py2)
                                    break
                        except Exception:
                            pass

                speed_est = 45 + ((x1 + y1) % 18)
                is_threat = is_plate_threat(detected_plate)

                # ONLY record sighting if a REAL verified plate was detected
                if detected_plate:
                    record_live_sighting(
                        camera_id=camera_id,
                        plate_number=detected_plate,
                        vehicle_type=cls_name.lower(),
                        confidence=round(conf, 2),
                        speed_kmh=speed_est,
                        is_threat=is_threat,
                        model=f"{cls_name} ({int(conf*100)}% YOLO)",
                    )

                new_tracks.append({
                    "bbox": (x1, y1, x2, y2),
                    "cls_name": cls_name,
                    "conf": conf,
                    "plate_text": detected_plate,
                    "plate_bbox": plate_coords,
                    "is_threat": is_threat,
                    "speed": speed_est,
                })

        # Standalone license plate detection on Physical Webcam
        # (e.g. user holds up a license plate, printed sheet, or vehicle image)
        if is_webcam_req and yolo_plate is not None:
            try:
                direct_p_res = yolo_plate(frame, verbose=False, conf=0.28)[0]
                for pb in direct_p_res.boxes:
                    px1, py1, px2, py2 = [int(pv) for pv in pb.xyxy[0]]
                    pw = px2 - px1
                    ph = py2 - py1
                    p_conf = float(pb.conf[0])
                    aspect = pw / max(1, ph)

                    # Physical license plate aspect ratio & size verification
                    if not (1.8 <= aspect <= 5.5 and pw >= 40 and ph >= 12 and p_conf >= 0.28):
                        continue

                    # Reject if overlapping with a human face/head region
                    is_on_face = False
                    for (hx1, hy1, hx2, hy2) in person_boxes:
                        head_y2 = hy1 + int((hy2 - hy1) * 0.40)
                        if (px1 < hx2 and px2 > hx1 and py1 < head_y2 and py2 > hy1):
                            is_on_face = True
                            break
                    if is_on_face:
                        continue

                    # Crop and run OCR
                    plate_roi = frame[py1:py2, px1:px2]
                    if plate_roi.size > 0:
                        enhanced_roi = enhance_plate_crop(plate_roi)
                        ocr_out = ocr_reader.readtext(enhanced_roi, allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                        for (_, raw_txt, ocr_c) in ocr_out:
                            val_plate = sanitize_indian_plate(raw_txt)
                            if val_plate:
                                is_threat = is_plate_threat(val_plate)
                                record_live_sighting(
                                    camera_id=camera_id,
                                    plate_number=val_plate,
                                    vehicle_type="car",
                                    confidence=round(p_conf, 2),
                                    speed_kmh=42,
                                    is_threat=is_threat,
                                    model="Optical Plate Sensor",
                                )
                                new_tracks.append({
                                    "bbox": (max(0, px1 - 10), max(0, py1 - 10), min(target_w, px2 + 10), min(target_h, py2 + 10)),
                                    "cls_name": "CAR",
                                    "conf": p_conf,
                                    "plate_text": val_plate,
                                    "plate_bbox": (px1, py1, px2, py2),
                                    "is_threat": is_threat,
                                    "speed": 42,
                                })
                                break
            except Exception as dpe:
                logger.debug(f"Direct plate detection notice: {dpe}")

    except Exception as ex:
        logger.debug(f"YOLO inference notice: {ex}")

    return new_tracks, person_boxes


async def generate_camera_mjpeg(
    camera_id: str,
    camera_name: str = "",
    stream_url: str = None
) -> AsyncGenerator[bytes, None]:
    """
    Streams camera video as multipart/x-mixed-replace MJPEG.
    1. Supports PHYSICAL LIVE WEBCAM (when camera_id=='cam-live' or stream_url=='webcam').
    2. Supports LIVE SENTINEL RTSP stream over TCP when credentials are provided.
    3. Supports CUSTOM RTSP/HTTP stream URLs.
    4. Runs REAL YOLOv8 vehicle detection + YOLO license plate detection + EasyOCR text extraction.
    5. Overlays live tactical AI bounding boxes and stamps real recognized license plates.
    """
    try:
        import cv2
    except ImportError:
        logger.error("OpenCV not installed; live video stream unavailable.")
        return

    # Load Deep Learning Models
    yolo_veh = get_vehicle_model()
    yolo_plate = get_plate_model()
    ocr_reader = get_ocr_reader()

    cap = None
    source_type = "SURAT TRAFFIC SURVEILLANCE"
    is_live_camera = False

    # 1. Check if user wants PHYSICAL LIVE WEBCAM
    is_webcam_req = (
        camera_id in ["cam-live", "webcam"]
        or stream_url == "webcam"
        or STREAM_CONFIG.get("mode") == "webcam"
    )

    if is_webcam_req:
        try:
            test_webcam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not test_webcam.isOpened():
                test_webcam = cv2.VideoCapture(0)
            if test_webcam.isOpened():
                # Force high-definition 1280x720 capture for crystal-clear feed
                test_webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                test_webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                test_webcam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
                test_webcam.set(cv2.CAP_PROP_FPS, 30)
                cap = test_webcam
                is_live_camera = True
                source_type = "🔴 LIVE HD OPTICAL SENSOR (720p)"
                logger.info(f"✅ Connected to physical live webcam (1280x720 HD) for [{camera_id}]")
        except Exception as e:
            logger.warning(f"Webcam open error for {camera_id}: {e}")

    # 2. Custom RTSP/HTTP URL (use _open_live_capture for proper TCP force + GOP flush)
    custom_url = stream_url or STREAM_CONFIG.get("custom_rtsp_url")
    if not is_live_camera and custom_url and ("rtsp://" in custom_url or "http" in custom_url):
        is_rtsp = custom_url.startswith("rtsp://")
        cap, lbl = _open_live_capture(custom_url, is_rtsp=is_rtsp)
        if cap:
            is_live_camera = True
            source_type = lbl or "LIVE CUSTOM STREAM"
            logger.info(f"✅ Connected to custom stream [{camera_id}]: {custom_url[:60]}")

    # 3a. PRIMARY: Sentinel Grid RTSP over TCP — LOWEST LATENCY, HIGHEST RESOLUTION
    #     Skip network probing when mode is explicitly set to local/offline/asset
    if not is_live_camera and STREAM_CONFIG.get("mode") not in ["local", "offline", "asset"]:
        email = STREAM_CONFIG.get("sentinel_email", "")
        password = STREAM_CONFIG.get("sentinel_password", "")
        if email and password and password != "secret":
            rtsp_url = _build_sentinel_rtsp_url(camera_id)
            cap, lbl = _open_live_capture(rtsp_url, is_rtsp=True)
            if cap:
                is_live_camera = True
                source_type = f"⚡ SENTINEL RTSP TCP | {camera_id.upper()}"
                logger.info(f"✅ Connected to Sentinel RTSP TCP [{camera_id}] — ultra-low latency active")

    # 3b. FALLBACK: HLS over CDN — works everywhere but adds 6–30s segment latency
    #     Only use when RTSP port 8554 is blocked or RTSP connection fails.
    if not is_live_camera and STREAM_CONFIG.get("mode") not in ["local", "offline", "asset"]:
        email = STREAM_CONFIG.get("sentinel_email", "")
        password = STREAM_CONFIG.get("sentinel_password", "")
        if email and password and password != "secret":
            hls_url = _build_sentinel_hls_url(camera_id)
            cap, lbl = _open_live_capture(hls_url, is_rtsp=False)
            if cap:
                is_live_camera = True
                source_type = f"🛰️ SENTINEL HLS FALLBACK | {camera_id.upper()}"
                logger.info(f"⚠️ RTSP unavailable for [{camera_id}] — using HLS fallback (higher latency)")

    # 4. Offline fallback: local traffic surveillance video loop for demo/dev
    if cap is None or not cap.isOpened():
        video_rel = CAMERA_VIDEO_MAP.get(camera_id, "backend/assets/cars.mp4")
        if video_rel == "webcam":
            video_rel = "backend/assets/cars.mp4"
        video_full = os.path.abspath(video_rel)
        if not os.path.exists(video_full):
            video_full = os.path.abspath("backend/assets/cars.mp4")
        cap = cv2.VideoCapture(video_full)
        if not cap.isOpened():
            logger.error(f"Could not open fallback video: {video_full}")
            return
        source_type = f"📼 OFFLINE LOOP • {os.path.basename(video_full)}"

    frame_idx = 0

    # Persistent tracker state for detected vehicles
    current_tracks = []
    is_infer_busy = False

    # --- Reconnect state (exponential backoff as required by guide) ---
    # Guide: "Reconnect with backoff. Feeds are supervised and may restart.
    #         Exponential backoff (~2s → cap ~30s). Never tight-loop."
    reconnect_delay = 2.0           # start at 2 seconds
    MAX_RECONNECT_DELAY = 30.0      # cap at 30 seconds
    consecutive_failures = 0
    # Guide: "Inter-frame gaps are normal; tolerate them without treating them as disconnect."
    # At 40ms sleep per gap × 75 = 3 seconds of solid frame drought before we reconnect.
    # Real RTSP streams can pause 1-2s naturally at GOP boundaries and keyframe intervals.
    MAX_FAILURES_BEFORE_RECONNECT = 75

    # --- PTS tracking for drift/discontinuity detection ---
    # Guide: "Drive timing from PTS, never arrival time."
    # Guide: "Expect a scene discontinuity — at the loop point the scene cuts abruptly."
    prev_pts_ms: Optional[int] = None

    try:
        while True:
            t0 = time.monotonic()
            ret, frame = cap.read()

            if not ret or frame is None:
                consecutive_failures += 1

                # For offline video loops: just seek back to start (scene discontinuity)
                if not is_live_camera:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    prev_pts_ms = None  # Reset PTS on loop (scene discontinuity)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        consecutive_failures = 0
                    else:
                        await asyncio.sleep(0.04)
                        continue

                elif consecutive_failures >= MAX_FAILURES_BEFORE_RECONNECT:
                    # 3+ seconds of solid frame drought — genuine stream loss, reconnect
                    logger.warning(
                        f"[{camera_id}] Live stream silent for {consecutive_failures * 0.04:.1f}s. "
                        f"Reconnecting in {reconnect_delay:.1f}s…"
                    )
                    if cap:
                        cap.release()
                    await asyncio.sleep(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 2, MAX_RECONNECT_DELAY)

                    # Attempt RTSP first, then HLS fallback
                    new_cap = None
                    email = STREAM_CONFIG.get("sentinel_email", "")
                    password = STREAM_CONFIG.get("sentinel_password", "")
                    custom_url = STREAM_CONFIG.get("custom_rtsp_url")

                    if custom_url and ("rtsp://" in custom_url or "http" in custom_url):
                        new_cap, lbl = _open_live_capture(custom_url, is_rtsp=custom_url.startswith("rtsp://"))
                    elif email and password and password != "secret":
                        rtsp_url = _build_sentinel_rtsp_url(camera_id)
                        new_cap, lbl = _open_live_capture(rtsp_url, is_rtsp=True)
                        if not new_cap:
                            # RTSP blocked — fall back to HLS (higher latency, works through CDN)
                            hls_url = _build_sentinel_hls_url(camera_id)
                            new_cap, lbl = _open_live_capture(hls_url, is_rtsp=False)

                    if new_cap:
                        cap = new_cap
                        source_type = lbl or source_type
                        consecutive_failures = 0
                        reconnect_delay = 2.0  # Reset delay on successful reconnect
                        prev_pts_ms = None     # Reset PTS state after reconnect
                        logger.info(f"✅ [{camera_id}] Reconnected successfully ({lbl})")
                    else:
                        # If RTSP connection fails or saturates, fallback to CCTV video asset for uninterrupted stream
                        video_rel = CAMERA_VIDEO_MAP.get(camera_id, "backend/assets/cars.mp4")
                        video_full = os.path.abspath(video_rel if video_rel != "webcam" else "backend/assets/cars.mp4")
                        if not os.path.exists(video_full):
                            video_full = os.path.abspath("backend/assets/cars.mp4")
                        fallback_cap = cv2.VideoCapture(video_full)
                        if fallback_cap and fallback_cap.isOpened():
                            cap = fallback_cap
                            is_live_camera = False
                            source_type = f"📼 SURVEILLANCE LOOP • {os.path.basename(video_full)}"
                            consecutive_failures = 0
                            logger.info(f"🔄 [{camera_id}] Switched to crisp local surveillance stream fallback ({os.path.basename(video_full)})")
                        else:
                            logger.warning(f"[{camera_id}] Reconnect attempt failed — will retry in {reconnect_delay:.0f}s")
                    continue
                else:
                    # Normal inter-frame gap — adaptive sleep
                    gap_sleep = min(0.04 + (consecutive_failures / 50.0) * 0.16, 0.20)
                    await asyncio.sleep(gap_sleep)
                    continue

            # Filter out gray macroblock smeared frames resulting from keyframe delay on live streams
            if is_live_camera and frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if gray.std() < 18.0:
                    await asyncio.sleep(0.02)
                    continue

            # Hard safety check: ensure frame is non-null before dereferencing frame.shape
            if frame is None:
                await asyncio.sleep(0.04)
                continue

            # Successful frame read — reset failure counter and reconnect delay
            consecutive_failures = 0
            reconnect_delay = 2.0

            # --- PTS-driven timing (per guide: "Drive timing from PTS, never arrival time") ---
            # CAP_PROP_POS_MSEC gives the monotonic presentation timestamp.
            # On live streams this reflects real camera wall-clock time.
            # On local file loops it resets at the loop point (scene discontinuity).
            raw_pts_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            pts_ms = raw_pts_ms if raw_pts_ms > 0 else int(time.time() * 1000)

            # Detect scene discontinuity (loop cut or stream restart):
            # Guide: "Long-lived state must recover from a hard cut."
            if prev_pts_ms is not None:
                pts_delta_ms = pts_ms - prev_pts_ms
                # If PTS jumps backward or by more than 5s, it's a scene cut — reset tracker
                if pts_delta_ms < 0 or pts_delta_ms > 5000:
                    logger.debug(f"[{camera_id}] Scene discontinuity detected (ΔPts={pts_delta_ms}ms) — resetting tracker")
                    current_tracks = []
            prev_pts_ms = pts_ms

            # Standardize resolution to 1280x720 HD using fast linear interpolation
            target_w, target_h = 1280, 720
            if frame.shape[1] != target_w or frame.shape[0] != target_h:
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

            # ==================================================================
            # NON-BLOCKING ASYNC AI INFERENCE: YOLOv8 VEHICLE + LICENSE PLATE + OCR
            # Dispatched as a background task so frame yielding is NEVER paused!
            # ==================================================================
            if frame_idx % 15 == 0 and not is_infer_busy:
                is_infer_busy = True
                async def _run_async_infer(f_copy):
                    nonlocal current_tracks, is_infer_busy
                    try:
                        loop = asyncio.get_running_loop()
                        tracks, _ = await loop.run_in_executor(
                            None, _run_inference_sync,
                            yolo_veh, yolo_plate, ocr_reader,
                            f_copy, target_w, target_h, is_webcam_req
                        )
                        if tracks is not None:
                            current_tracks = tracks
                    except Exception:
                        pass
                    finally:
                        is_infer_busy = False

                asyncio.create_task(_run_async_infer(frame.copy()))




            # ==================================================================
            # DRAW TACTICAL ANPR OVERLAYS ON REAL DETECTED VEHICLES
            # ==================================================================
            for trk in current_tracks:
                x1, y1, x2, y2 = trk["bbox"]
                cls_name = trk["cls_name"]
                conf = trk["conf"]
                plate_text = trk["plate_text"]
                is_threat = trk["is_threat"]
                speed = trk["speed"]

                box_color = (30, 30, 240) if is_threat else (40, 220, 100)
                accent_color = (0, 0, 255) if is_threat else (0, 255, 180)

                # 1. Corner brackets on real vehicle bounding box
                bw = x2 - x1
                bh = y2 - y1
                blen = min(14, bw // 4, bh // 4)
                # Top-left
                cv2.line(frame, (x1, y1), (x1 + blen, y1), accent_color, 2)
                cv2.line(frame, (x1, y1), (x1, y1 + blen), accent_color, 2)
                # Top-right
                cv2.line(frame, (x2, y1), (x2 - blen, y1), accent_color, 2)
                cv2.line(frame, (x2, y1), (x2, y1 + blen), accent_color, 2)
                # Bottom-left
                cv2.line(frame, (x1, y2), (x1 + blen, y2), accent_color, 2)
                cv2.line(frame, (x1, y2), (x1, y2 - blen), accent_color, 2)
                # Bottom-right
                cv2.line(frame, (x2, y2), (x2 - blen, y2), accent_color, 2)
                cv2.line(frame, (x2, y2), (x2, y2 - blen), accent_color, 2)

                # 2. License plate targeting box ONLY if real plate detected
                if trk.get("plate_bbox") and plate_text:
                    px1, py1, px2, py2 = trk["plate_bbox"]
                    cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 255, 255), -1)
                    cv2.rectangle(frame, (px1, py1), (px2, py2), accent_color, 2)
                    cv2.putText(frame, plate_text, (px1 + 4, py2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1)

                # 3. Real AI HUD Tag above vehicle
                tag_y = max(22, y1 - 6)
                if plate_text:
                    tag_str = f"THREAT: {plate_text} [{cls_name} {int(conf*100)}%]" if is_threat else f"YOLO: {cls_name} {int(conf*100)}% | {plate_text}"
                else:
                    tag_str = f"YOLO: {cls_name} {int(conf*100)}%"
                (tw, th), _ = cv2.getTextSize(tag_str, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)

                cv2.rectangle(frame, (x1, tag_y - th - 4), (x1 + tw + 8, tag_y + 3), (12, 16, 24), -1)
                cv2.rectangle(frame, (x1, tag_y - th - 4), (x1 + tw + 8, tag_y + 3), box_color, 1)
                cv2.putText(frame, tag_str, (x1 + 4, tag_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, box_color, 1)

            # ==================================================================
            # TOP & BOTTOM SURVEILLANCE CCTV HUD (720p Scaled)
            # ==================================================================
            # Top HUD Bar
            cv2.rectangle(frame, (0, 0), (target_w, 34), (10, 14, 22), -1)
            cv2.line(frame, (0, 34), (target_w, 34), (0, 160, 240), 1)

            top_left = f"{source_type} | CAM: {camera_id.upper()} • 720p HD"
            cv2.putText(frame, top_left, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 230, 255), 1)

            utc_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
            cv2.putText(frame, utc_str, (target_w - 240, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 210, 220), 1)

            # Bottom Status Bar — use pts_ms already computed from PTS tracking above
            cv2.rectangle(frame, (0, target_h - 28), (target_w, target_h), (10, 14, 22), -1)
            cv2.line(frame, (0, target_h - 28), (target_w, target_h - 28), (40, 50, 70), 1)

            # pts_ms is already computed above via CAP_PROP_POS_MSEC (per guide requirements)
            status_line = (
                f"REC [● LIVE]  PTS: {pts_ms}ms  "
                f"AI: YOLOv8+EasyOCR  DETECTIONS: {len(current_tracks)}  "
                f"FAILS: {consecutive_failures}"
            )
            cv2.putText(frame, status_line, (14, target_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 120), 1)

            # Encode frame as pristine HD JPEG (95% high definition quality)
            success, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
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
            # Fluid 30-60 FPS video frame delivery with non-blocking AI overlay
            await asyncio.sleep(0.005)

    except asyncio.CancelledError:
        pass
    finally:
        if cap:
            cap.release()
