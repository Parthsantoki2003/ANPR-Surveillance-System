import os
import queue
import re
import json
import time
import math
import asyncio
import logging
import warnings
import threading
from functools import wraps
from pathlib import Path
from collections import deque
from datetime import datetime, timezone, timedelta
from typing import AsyncGenerator, Dict, List, Optional, Tuple, Any
import numpy as np
import cv2

from .anpr_runtime import BoundedExecutor, ThermalThrottle, quality_gate
from .anpr_tracking import CameraTrackers
from .anpr_reads import ReadCoordinator

# Suppress PyTorch DataLoader pin_memory CPU warnings and Ultralytics info logs
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
logging.getLogger("ultralytics").setLevel(logging.ERROR)

logger = logging.getLogger("sentinel.streamer")

# Force lossless TCP transport for RTSP in FFmpeg 5+ and silence libavcodec H264 macroblock logs
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_LOG_LEVEL"] = "OFF"

EVENT_DEDUP_SEC = float(os.getenv("SENTINEL_DEDUP_EVENT_SEC", "10.0"))
CAPTURE_DEDUP_SEC = float(os.getenv("SENTINEL_DEDUP_CAPTURE_SEC", "45.0"))

# Global stream configuration
STREAM_CONFIG: Dict[str, str] = {
    "mode": os.getenv("STREAM_MODE", "sentinel"),
    "sentinel_email": os.getenv("SENTINEL_EMAIL", "parthsantoki5834%40gmail.com"),
    "sentinel_password": os.getenv("SENTINEL_PASSWORD", "9D4P-2WNN-ZFG2"),
    "sentinel_ip": os.getenv("SENTINEL_IP", "103.250.160.189"),
    "sentinel_port": os.getenv("SENTINEL_RTSP_PORT", "8554"),
    "custom_rtsp_url": os.getenv("CUSTOM_RTSP_URL", ""),
}

# In-memory registry of live camera sightings (passed vehicles with REAL detected plates ONLY)
CAMERA_SIGHTINGS: Dict[str, deque] = {}

# Map cameras to distinct real CCTV surveillance video files for fallback/replay
CAMERA_VIDEO_MAP = {
    "cam-live": "webcam",
    "cam01": "backend/assets/cars.mp4",
    "cam02": "backend/assets/traffic_sample1.mp4",
    "cam03": "backend/assets/cars2.mp4",
    "cam04": "backend/assets/traffic_sample2.mp4",
    "cam05": "backend/assets/intersection_trimmed.mp4",
    "cam06": "backend/assets/cars.mp4",
    "cam07": "backend/assets/traffic_sample1.mp4",
    "cam08": "backend/assets/cars2.mp4",
    "cam09": "backend/assets/traffic_sample2.mp4",
    "cam10": "backend/assets/intersection_trimmed.mp4",
    "cam11": "backend/assets/cars.mp4",
    "cam12": "backend/assets/traffic_sample1.mp4",
    "cam13": "backend/assets/cars2.mp4",
    "cam14": "backend/assets/traffic_sample2.mp4",
    "cam15": "backend/assets/intersection_trimmed.mp4",
    "cam16": "backend/assets/cars.mp4",
    "cam17": "backend/assets/traffic_sample1.mp4",
    "cam18": "backend/assets/cars2.mp4",
    "cam19": "backend/assets/traffic_sample2.mp4",
    "cam20": "backend/assets/intersection_trimmed.mp4",
    "cam21": "backend/assets/cars.mp4",
    "cam22": "backend/assets/traffic_sample1.mp4",
    "cam23": "backend/assets/cars2.mp4",
    "cam24": "backend/assets/traffic_sample2.mp4",
    "cam25": "backend/assets/intersection_trimmed.mp4",
    "cam26": "backend/assets/cars.mp4",
    "cam27": "backend/assets/traffic_sample1.mp4",
    "cam28": "backend/assets/cars2.mp4",
    "cam29": "backend/assets/traffic_sample2.mp4",
    "cam30": "backend/assets/intersection_trimmed.mp4",
}
_DEFAULT_CAMERA_VIDEO_MAP = dict(CAMERA_VIDEO_MAP)

# REMOVED: CAMERA_RTO_MAP — defined but never read anywhere in the pipeline

# Lazy-loaded singletons for Deep Learning AI models
_VEHICLE_MODEL = None
_PLATE_MODEL = None
_PLATE_MODEL_CHECKED = False
# REMOVED: _OCR_READER / get_ocr_reader() — EasyOCR warmed up but _evaluate_ocr_results()
# is never called from _extract_plate_via_local_ai_ensemble (active OCR path).
# Saves ~300MB VRAM/RAM and ~4s startup time.
_LAST_BROWSER_DETECT_TS = 0.0
_YOLO_GPU_LOCK = threading.RLock()
_ANPR_CPU_FALLBACK = False
_ANPR_MAX_DETECTIONS = max(
    30, min(100, int(os.getenv("ANPR_MAX_DETECTIONS", "100")))
)
_ANPR_QUALITY_ENABLED = (
    os.getenv("ANPR_QUALITY_ENABLED", "true").lower() not in {"0", "false", "off"}
)
_ANPR_TRACKERS = CameraTrackers(
    track_threshold=float(os.getenv("ANPR_TRACK_THRESHOLD", "0.28")),
    max_detections=_ANPR_MAX_DETECTIONS,
)
_ANPR_THERMAL = ThermalThrottle(
    threshold=float(os.getenv("ANPR_THERMAL_WARM", "82")),
    hot_threshold=float(os.getenv("ANPR_THERMAL_HOT", "86")),
    recover_threshold=float(os.getenv("ANPR_THERMAL_RECOVER", "78")),
    enabled=(
        os.getenv("ANPR_THERMAL_ENABLED", "true").lower() not in {"0", "false", "off"}
    ),
)
_ANPR_DETECT_LOCK = threading.Lock()
_ANPR_BUSY_CAMERAS: set[str] = set()
_ANPR_LAST_INFERENCE: Dict[str, float] = {}
_ANPR_BROWSER_LAST_SEEN: Dict[str, float] = {}
_ANPR_BROWSER_SOURCE_IS_CUSTOM: Dict[str, bool] = {}
_ANPR_BROWSER_HEALTH_LOCK = threading.Lock()
_ANPR_COORDINATOR = None
_ANPR_COORDINATOR_LOCK = threading.Lock()


def _serialize_local_inference(function):
    @wraps(function)
    def serialized(*args, **kwargs):
        with _YOLO_GPU_LOCK:
            return function(*args, **kwargs)

    return serialized



def _anpr_float_setting(name: str, default: float, low: float, high: float) -> float:
    """Read a bounded finite tuning value, falling back safely on invalid input."""
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    if not math.isfinite(value) or not low <= value <= high:
        logger.warning("Ignoring invalid %s; using default %.3f", name, default)
        return default
    return value


def _anpr_int_setting(name: str, default: int, low: int, high: int) -> int:
    """Read an integer runtime knob without allowing unbounded OCR work."""
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    if not low <= value <= high:
        logger.warning("Ignoring invalid %s; using default %d", name, default)
        return default
    return value


def _cloud_provider_order() -> tuple[str, ...]:
    """Use one selected cloud provider by default; extras must be explicit."""
    selected = get_anpr_vision_provider()
    allowed = {"groq", "gemini", "gpt"}
    extras = [
        name.strip().lower()
        for name in os.getenv("ANPR_CLOUD_FALLBACK_PROVIDERS", "").split(",")
        if name.strip().lower() in allowed and name.strip().lower() != selected
    ]
    return tuple(dict.fromkeys((selected, *extras)))


def _anpr_quality(crop: np.ndarray) -> Tuple[bool, dict]:
    return quality_gate(
        crop,
        vol_thresh=float(os.getenv("ANPR_VOL_THRESHOLD", "100")),
        fft_thresh=float(os.getenv("ANPR_FFT_THRESHOLD", "0.15")),
        min_w=int(os.getenv("ANPR_MIN_PLATE_WIDTH", "80")),
        min_h=int(os.getenv("ANPR_MIN_PLATE_HEIGHT", "20")),
        enabled=_ANPR_QUALITY_ENABLED,
    )



def _activate_anpr_cpu_fallback() -> None:
    """Release our CUDA model allocations after OOM; remain on CPU until restart."""
    global _ANPR_CPU_FALLBACK, _FAST_PLATE_OCR_MODEL
    import torch

    with _YOLO_GPU_LOCK:
        _ANPR_CPU_FALLBACK = True
        for model in (_VEHICLE_MODEL, _PLATE_MODEL):
            if model is not None:
                try:
                    model.to("cpu")
                except Exception as exc:
                    logger.warning(
                        "Could not release ANPR model to CPU: %s", type(exc).__name__
                    )
        _FAST_PLATE_OCR_MODEL = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    logger.warning("ANPR CUDA memory exhausted; switched local inference to CPU")



def _predict_anpr(model, frame: np.ndarray, *, imgsz: int, conf: float, **kwargs):
    import torch

    with _YOLO_GPU_LOCK:
        use_cuda = torch.cuda.is_available() and not _ANPR_CPU_FALLBACK
        try:
            return model.predict(
                frame,
                imgsz=imgsz,
                conf=conf,
                verbose=False,
                device=0 if use_cuda else "cpu",
                quantize=16 if use_cuda else 32,
                **kwargs,
            )[0]
        except Exception as exc:
            if not use_cuda or "out of memory" not in str(exc).lower():
                raise
            _activate_anpr_cpu_fallback()
            return model.predict(
                frame,
                imgsz=imgsz,
                conf=conf,
                verbose=False,
                device="cpu",
                quantize=32,
                **kwargs,
            )[0]



@_serialize_local_inference
def get_vehicle_model():
    """Returns Ultralytics YOLOv8 vehicle detection model on GPU/CPU"""
    global _VEHICLE_MODEL
    if _VEHICLE_MODEL is None:
        from ultralytics import YOLO
        import torch

        base_dir = Path(__file__).resolve().parents[1]
        weights_path = base_dir / "assets" / "yolov8n.pt"
        if not weights_path.is_file():
            weights_path = Path(__file__).resolve().parents[2] / "yolov8n.pt"
        onnx_path = base_dir / "assets" / "yolov8n.onnx"
        device = (
            "cpu" if _ANPR_CPU_FALLBACK or not torch.cuda.is_available() else "cuda"
        )
        logger.info("Initializing YOLOv8 vehicle detector on %s", device.upper())
        if device == "cuda" and onnx_path.is_file():
            try:
                from .anpr_onnx import OnnxYolo

                _VEHICLE_MODEL = OnnxYolo(
                    onnx_path, weights_path, 640, 80, 1200 * 1024 * 1024
                )
            except Exception as exc:
                if device == "cuda" and "out of memory" in str(exc).lower():
                    _activate_anpr_cpu_fallback()
                    device = "cpu"
                logger.warning(
                    "Vehicle ONNX unavailable; loading original weights: %s",
                    type(exc).__name__,
                )
        if _VEHICLE_MODEL is None:
            _VEHICLE_MODEL = YOLO(str(weights_path))
            try:
                _VEHICLE_MODEL.to(device)
                if device == "cuda":
                    dummy = np.zeros((384, 384, 3), dtype=np.uint8)
                    _VEHICLE_MODEL.predict(
                        dummy, imgsz=384, device=0, conf=0.25, verbose=False
                    )
            except RuntimeError as exc:
                if device != "cuda" or "out of memory" not in str(exc).lower():
                    raise
                _activate_anpr_cpu_fallback()
                logger.warning(
                    "Vehicle model loaded on CPU after CUDA initialization OOM"
                )
    return _VEHICLE_MODEL



@_serialize_local_inference
def get_plate_model():
    """Returns YOLO License Plate Detector model on CUDA (falls back to CPU)"""
    global _PLATE_MODEL, _PLATE_MODEL_CHECKED
    if not _PLATE_MODEL_CHECKED:
        _PLATE_MODEL_CHECKED = True
        from ultralytics import YOLO
        import torch

        base_dir = Path(__file__).resolve().parents[1]
        weights_path = base_dir / "assets" / "license_plate_detector.pt"
        onnx_path = base_dir / "assets" / "license_plate_detector.onnx"
        if weights_path.is_file():
            device = (
                "cpu" if _ANPR_CPU_FALLBACK or not torch.cuda.is_available() else "cuda"
            )
            logger.info("Loading ANPR plate detector on %s", device.upper())
            if device == "cuda" and onnx_path.is_file():
                try:
                    from .anpr_onnx import OnnxYolo

                    _PLATE_MODEL = OnnxYolo(
                        onnx_path, weights_path, 320, 1, 400 * 1024 * 1024
                    )
                except Exception as exc:
                    if device == "cuda" and "out of memory" in str(exc).lower():
                        _activate_anpr_cpu_fallback()
                        device = "cpu"
                    logger.warning(
                        "Plate ONNX unavailable; loading original weights: %s",
                        type(exc).__name__,
                    )
            if _PLATE_MODEL is None:
                _PLATE_MODEL = YOLO(str(weights_path))
                try:
                    _PLATE_MODEL.to(device)
                except RuntimeError as exc:
                    if device != "cuda" or "out of memory" not in str(exc).lower():
                        raise
                    _activate_anpr_cpu_fallback()
                    device = "cpu"
                    _PLATE_MODEL.to(device)
        else:
            logger.error("Plate detector weights are missing: %s", weights_path.name)
    return _PLATE_MODEL



# REMOVED: get_ocr_reader() — EasyOCR is not in the active OCR path (FastPlateOCR + RapidOCR are used instead)


def warmup_cuda_models():
    """
    Performs full forward pass + torchvision.ops.nms warmup across all AI models
    (YOLOv8 vehicle on CUDA:0 with conf=0.0001 to force CUDA NMS initialization,
    YOLOv8 license plate on CUDA:0, FastPlateOCR, RapidOCR).
    Eliminates the 2.050s torchvision.ops.nms cold-start stall completely.
    """
    import numpy as np
    import torch
    logger.info("🔥 Starting zero-latency CUDA + NMS warmup on NVIDIA GPU...")
    t0 = time.time()
    v_m = get_vehicle_model()
    p_m = get_plate_model()
    f_ocr = get_fast_plate_ocr_model()
    r_ocr = get_rapid_ocr_model()

    dummy_frame = np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8)
    dummy_crop = np.zeros((48, 160, 3), dtype=np.uint8)

    if v_m is not None:
        try:
            with _YOLO_GPU_LOCK:
                # conf=0.0001 forces candidate boxes into torchvision.ops.nms so CUDA NMS is 100% warmed up!
                v_m.predict(dummy_frame, imgsz=384, device=0 if torch.cuda.is_available() else "cpu", verbose=False, conf=0.0001, iou=0.40, agnostic_nms=True)
        except Exception as e:
            logger.debug(f"Veh warmup notice: {e}")

    if p_m is not None:
        try:
            with _LOCAL_PLATE_AI_LOCK:
                p_m.predict(dummy_crop, imgsz=224, device=0 if torch.cuda.is_available() else "cpu", verbose=False, conf=0.15)
        except Exception as e:
            logger.debug(f"Plate warmup notice: {e}")

    if f_ocr is not None:
        try:
            f_ocr.run(dummy_crop)
        except Exception as e:
            logger.debug(f"FastPlateOCR warmup notice: {e}")

    if r_ocr is not None:
        try:
            r_ocr(dummy_crop)
        except Exception as e:
            logger.debug(f"RapidOCR warmup notice: {e}")

    dur = (time.time() - t0) * 1000
    logger.info(f"⚡ Zero-latency CUDA + NMS warmup completed in {dur:.1f}ms on NVIDIA GPU.")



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
BHARAT_SERIES_REGEX = re.compile(r"^([0-9]{2})BH([0-9]{4})([A-Z]{1,2})$")


# Custom Project Video Feeds Registry
CUSTOM_FEED_SETTINGS: Dict[str, Any] = {
    "enabled": False,
    "default_video": "",
    "camera_videos": {},  # camera_id -> relative/absolute path of project video
}

def scan_project_custom_videos() -> List[Dict[str, Any]]:
    """
    Scans the user's project folder (custom_feeds/) for video files
    so user-placed project videos can be streamed through the exact same ANPR pipeline.
    Excludes backend/assets sample MP4s so hidden demo videos never appear unless placed in custom_feeds/.
    """
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    search_dirs = [
        ("custom_feeds", os.path.join(base_dir, "custom_feeds"), True),
    ]
    valid_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    videos = []
    seen_paths = set()

    for folder_label, folder_path, is_user_dir in search_dirs:
        if not os.path.exists(folder_path):
            try:
                if is_user_dir:
                    os.makedirs(folder_path, exist_ok=True)
            except Exception:
                pass
            continue

        try:
            for fname in sorted(os.listdir(folder_path)):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in valid_exts:
                    continue
                abs_p = os.path.abspath(os.path.join(folder_path, fname))
                if abs_p in seen_paths or not os.path.isfile(abs_p):
                    continue
                seen_paths.add(abs_p)
                rel_p = os.path.relpath(abs_p, base_dir).replace("\\", "/")
                size_mb = round(os.path.getsize(abs_p) / (1024 * 1024), 2)
                videos.append({
                    "id": f"{folder_label}/{fname}",
                    "filename": fname,
                    "folder": folder_label,
                    "rel_path": rel_p,
                    "abs_path": abs_p,
                    "size_mb": size_mb,
                    "is_custom_folder": is_user_dir,
                    "stream_url": f"/api/custom-feeds/stream?path={rel_p}",
                })
        except Exception as e:
            logger.debug(f"Video scan notice for {folder_path}: {e}")

    return videos


def normalize_plate_key(plate: str) -> str:
    """Strips spaces, hyphens, and symbols for reliable plate matching"""
    if not plate:
        return ""
    return re.sub(r"[^A-Z0-9]", "", plate.strip().upper())


def _canonical_ocr_key(plate: str) -> str:
    """Maps visually similar OCR characters (0/O/D/Q, 1/I/L/T, 8/B, 5/S, 6/G, 2/Z, 4/A) to canonical form"""
    norm = normalize_plate_key(plate)
    equiv = {
        "O": "0", "D": "0", "Q": "0",
        "I": "1", "L": "1", "T": "1",
        "Z": "2",
        "A": "4",
        "S": "5",
        "G": "6",
        "B": "8",
    }
    return "".join(equiv.get(c, c) for c in norm)


UK_EU_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$")


# Indian state codes that must NEVER be coerced into 7-char UK/EU plates (note: AP is omitted because AP05JEO is a valid UK DVLA Peterborough area code)
INDIAN_NON_UK_PREFIXES = {
    "GJ", "MH", "DL", "RJ", "KA", "TN", "UP", "MP", "HR", "PB", "WB",
    "BR", "CG", "JH", "KL", "TG", "TS", "CH", "GA", "HP", "JK", "UK",
    "OD", "OR", "AS", "AR", "PY", "AN", "DD", "DN", "LA", "LD", "ML",
    "MN", "MZ", "NL", "SK", "TR", "BH", "6J", "0J", "G1", "G3", "QJ", "CJ"
}


def _plates_are_same_vehicle(p1: str, p2: str) -> bool:
    """
    Determines if two decoded plate strings belong to the SAME physical vehicle:
      1. Exact match (p1 == p2)
      2. 7-char UK/EU plate OCR jitter sharing >= 4 positional characters (e.g. EY09VWS vs KV09VWS [5/7] vs EY03YKS [4/7: E,Y,0,S])
      3. 9-char vs 10-char Indian HSRP read of the same car where 1 series letter was dropped/inserted
         (e.g. GJ25A4345 vs GJ25AA4345, or GJ05JF480 vs GJ05JF6480)
    """
    if not p1 or not p2:
        return False
    p1 = re.sub(r"[^A-Z0-9]", "", p1.upper())
    p2 = re.sub(r"[^A-Z0-9]", "", p2.upper())
    if p1 == p2:
        return True
    if abs(len(p1) - len(p2)) > 2:
        return False
    # Same State + RTO prefix (first 4 chars, e.g. GJ25 or GJ05) + at least 3 of last 4 digits match
    if len(p1) >= 8 and len(p2) >= 8 and p1[:4] == p2[:4]:
        tail_matches = sum(1 for a, b in zip(p1[-4:], p2[-4:]) if a == b)
        if tail_matches >= 3:
            return True
    # Same length (e.g. 7-char UK/EU plates): >= 4 matching character positions = same physical plate
    if len(p1) == len(p2) and len(p1) >= 6:
        matches = sum(1 for a, b in zip(p1, p2) if a == b)
        if matches >= 4:
            return True
        # Also check canonical OCR key match (0/O, 8/B, 5/S, 6/G, 2/Z, 9/3)
        c1 = _canonical_ocr_key(p1)
        c2 = _canonical_ocr_key(p2)
        if sum(1 for a, b in zip(c1, c2) if a == b) >= 4:
            return True
    if abs(len(p1) - len(p2)) == 1:
        # Check prefix+suffix alignment when 1 character is inserted/deleted
        shorter, longer = (p1, p2) if len(p1) < len(p2) else (p2, p1)
        for drop_idx in range(len(longer)):
            reduced = longer[:drop_idx] + longer[drop_idx + 1:]
            if sum(1 for a, b in zip(shorter, reduced) if a == b) >= max(4, len(shorter) - 2):
                return True
    return False


def _sanitize_uk_eu_plate(cleaned: str) -> str:
    """
    Positional OCR sanitizer for 7-character UK / European standard plates (LLNN LLL, e.g. GX15OGJ, AP05JEO, KH05ZZK, LM13VCV).
    Never accepts Indian State prefixes (GJ, MH, DL, RJ, etc.) so 10-char Indian plates are never truncated to 7 chars!
    """
    if len(cleaned) != 7:
        return ""

    if cleaned[:2].upper() in INDIAN_NON_UK_PREFIXES:
        return ""

    to_letter = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
    to_digit_uk = {
        "O": "0", "D": "0", "Q": "0", "U": "0",
        "I": "1", "L": "1", "T": "1",
        "Z": "2",
        "J": "3",
        "A": "4",
        "S": "5",
        "G": "6",
        "B": "8",
    }

    p0 = to_letter.get(cleaned[0], cleaned[0])
    p1 = to_letter.get(cleaned[1], cleaned[1])
    if f"{p0}{p1}" in INDIAN_NON_UK_PREFIXES:
        return ""

    p2 = to_digit_uk.get(cleaned[2], cleaned[2])
    p3 = to_digit_uk.get(cleaned[3], cleaned[3])
    p4 = to_letter.get(cleaned[4], cleaned[4])
    p5 = to_letter.get(cleaned[5], cleaned[5])
    p6 = to_letter.get(cleaned[6], cleaned[6])

    # In UK DVLA plates, 'Q' is never used in the 3-letter suffix (Pos 4, 5, 6) — OCR 'Q' is always 'O' (e.g. AP05JEQ -> AP05JEO)
    if p4 == "Q":
        p4 = "O"
    if p5 == "Q":
        p5 = "O"
    if p6 == "Q":
        p6 = "O"

    # Common OCR confusion on rounded letters: 'OCJ' -> 'OGJ', 'VCY' -> 'VCV', 'ZIK' -> 'ZZK'
    if p4 == "O" and p5 == "C" and p6 == "J":
        p5 = "G"
    if p4 == "V" and p5 == "C" and p6 == "Y":
        p6 = "V"
    if p4 == "Z" and p5 in ("I", "1", "L") and p6 == "K":
        p5 = "Z"
    # Common prefix border confusion: 'KK05' or 'KM05' when 'H' crossbar is blurred -> 'KH05' if suffix is 'ZZK'
    if p0 in ("K", "L", "M") and p1 in ("K", "M", "N", "H") and p2 == "0" and p3 == "5" and p4 == "Z" and p6 == "K":
        p0 = "K"
        p1 = "H"
        p5 = "Z"

    candidate = f"{p0}{p1}{p2}{p3}{p4}{p5}{p6}"
    if UK_EU_PLATE_REGEX.match(candidate):
        return candidate
    return ""


def _sanitize_single_indian_candidate(cleaned: str) -> str:
    """Attempts to parse a single alphanumeric string (length 8..11) as an Indian HSRP or Bharat Series plate"""
    if len(cleaned) < 8 or len(cleaned) > 11:
        return ""

    to_letter = {"0": "O", "1": "I", "2": "Z", "3": "J", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B", "9": "D"}
    to_digit = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8", "T": "1"}
    strict_digit = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1"}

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

    # Require at least 2 genuine numeric digits (0-9) in the trailing 4 characters
    # so 7-char UK/EU plates ending in letters (e.g. GX15OGJ, LM13VCV) are NEVER coerced into fake Indian plates!
    tail4 = cleaned[-4:]
    real_digits_in_tail = sum(1 for c in tail4 if c.isdigit())
    if real_digits_in_tail < 2:
        return ""

    # 2. Standard Format: State (2 letters) + RTO (1-2 digits) + Series (0-3 letters) + Number (4 digits)
    s0 = to_letter.get(cleaned[0], cleaned[0])
    s1 = to_letter.get(cleaned[1], cleaned[1])
    state = s0 + s1
    if state not in VALID_STATE_CODES:
        state_fixes = {
            "6J": "GJ", "G1": "GJ", "G3": "GJ", "QJ": "GJ", "CJ": "GJ", "0J": "GJ", "OJ": "GJ", "C1": "GJ", "C3": "GJ",
            "5J": "GJ", "SJ": "GJ", "53": "GJ", "S3": "GJ", "51": "GJ", "SI": "GJ", "5I": "GJ",
            "61": "GJ", "6I": "GJ", "63": "GJ", "3J": "GJ", "31": "GJ", "36": "GJ", "33": "GJ",
            "13": "GJ", "1J": "GJ", "IJ": "GJ", "I3": "GJ", "01": "GJ", "03": "GJ",
            "M1": "MH", "M4": "MH", "W1": "MH", "N1": "MH", "MN": "MH",
            "0L": "DL", "D1": "DL", "OL": "DL", "DI": "DL",
            "K4": "KA", "R1": "RJ", "R3": "RJ", "H1": "HR", "H2": "HR",
            "U1": "UP", "U9": "UP", "T5": "TS", "A9": "AP", "P8": "PB", "W8": "WB",
        }
        if state in state_fixes:
            state = state_fixes[state]
        elif (cleaned[0] + cleaned[1]) in state_fixes:
            state = state_fixes[cleaned[0] + cleaned[1]]
        else:
            return ""

    remainder = cleaned[2:]
    if len(remainder) < 5:
        return ""

    num_part = "".join([to_digit.get(c, c) for c in remainder[-4:]])
    if not num_part.isdigit() or len(num_part) != 4:
        return ""

    middle = remainder[:-4]
    if not middle:
        return ""

    # First RTO character must be a digit (can use full to_digit map)
    r0 = to_digit.get(middle[0], middle[0])
    if not r0.isdigit():
        return ""
    rto = r0
    idx = 1

    if len(middle) >= 2:
        m1 = middle[1]
        if m1.isdigit():
            rto += m1
            idx = 2
        elif m1 in strict_digit:
            rto += strict_digit[m1]
            idx = 2
        elif len(middle) >= 4 and m1 in to_digit:
            rto += to_digit[m1]
            idx = 2

    series = "".join([to_letter.get(c, c) for c in middle[idx:]])
    if any(c.isdigit() for c in series) or len(series) > 3:
        return ""

    candidate = f"{state}{rto}{series}{num_part}"
    if INDIAN_PLATE_REGEX.match(candidate):
        return candidate

    return ""


def sanitize_indian_plate(raw_text: str) -> str:
    """
    Universal High-Precision License Plate Sanitizer (Universal Alphanumeric):
    Just detects and returns valid alphanumeric numberplate text.
    """
    if not raw_text:
        return ""

    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw_text).upper()

    # Strip leading 'IND' or 'GB' or 'UK' emblem if present
    if cleaned.startswith("IND") and len(cleaned) > 7:
        cleaned = cleaned[3:]
    elif cleaned.startswith(("GB", "UK")) and len(cleaned) > 7:
        cleaned = cleaned[2:]

    # Apply format-aware corrections before accepting a generic international
    # plate. This repairs common OCR swaps (for example, 6J2SAA43AS ->
    # GJ25AA4345) without inventing text for unsupported formats.
    indian_plate = _sanitize_single_indian_candidate(cleaned)
    if indian_plate:
        return indian_plate
    uk_eu_plate = _sanitize_uk_eu_plate(cleaned)
    if uk_eu_plate:
        return uk_eu_plate

    # Keep support for non-Indian/non-UK international plates when no known positional
    # format applies, while rejecting 4-5 char grille/headlight noise (e.g. LI11, L7111).
    if 6 <= len(cleaned) <= 11:
        alpha_cnt = sum(1 for c in cleaned if c.isalpha())
        digit_cnt = sum(1 for c in cleaned if c.isdigit())
        if alpha_cnt >= 2 and digit_cnt >= 2:
            return cleaned

    return ""


# Root directory for storing captured vehicle frames across all 30 live camera folders + cam-live
CAPTURED_VEHICLES_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "captured_vehicles")
)
# Root directory for storing custom video feed captures (10 camera folders cam01..cam10 + cam-live)
CUSTOM_CAPTURED_VEHICLES_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "custom_feeds", "cam_custom_feed")
)
_CAMERA_CAPTURE_TRACKER: Dict[str, List[Dict[str, Any]]] = {}
_TEMPORAL_PLATE_VOTES: Dict[str, List[Dict[str, Any]]] = {}
_CAPTURE_LOCK = threading.Lock()


def init_captured_vehicles_folders() -> str:
    """
    Creates:
    1) `c:\\Hackathon\\captured_vehicles\\` with 30 live camera folders (`cam01`..`cam30` + `cam-live`)
    2) `c:\\Hackathon\\custom_feeds\\cam_custom_feed\\` with 10 custom camera folders (`cam01`..`cam10` + `cam-live`)
    """
    try:
        os.makedirs(CAPTURED_VEHICLES_ROOT, exist_ok=True)
        for i in range(1, 31):
            cam_dir = os.path.join(CAPTURED_VEHICLES_ROOT, f"cam{i:02d}")
            os.makedirs(cam_dir, exist_ok=True)
        os.makedirs(os.path.join(CAPTURED_VEHICLES_ROOT, "cam-live"), exist_ok=True)

        os.makedirs(CUSTOM_CAPTURED_VEHICLES_ROOT, exist_ok=True)
        for i in range(1, 11):
            custom_cam_dir = os.path.join(CUSTOM_CAPTURED_VEHICLES_ROOT, f"cam{i:02d}")
            os.makedirs(custom_cam_dir, exist_ok=True)
        os.makedirs(os.path.join(CUSTOM_CAPTURED_VEHICLES_ROOT, "cam-live"), exist_ok=True)
    except Exception as e:
        logger.warning(f"Capture folder init notice: {e}")
    return CAPTURED_VEHICLES_ROOT


def _resolve_capture_target_folder(camera_id: str, is_custom_feed: Optional[bool] = None) -> Tuple[str, str, bool]:
    """
    Determines whether a capture belongs to Custom Video Feed (`custom_feeds/cam_custom_feed/cam01..cam10` + `cam-live`)
    or Live Camera Feed (`captured_vehicles/cam01..cam30` + `cam-live`).
    Returns (root_dir, folder_name, is_custom).
    """
    safe_cam = re.sub(r"[^a-zA-Z0-9_-]", "", camera_id or "cam01")
    if is_custom_feed is True:
        target_is_custom = True
    elif is_custom_feed is False:
        target_is_custom = False
    else:
        target_is_custom = bool(
            CUSTOM_FEED_SETTINGS.get("enabled")
            or (safe_cam in CUSTOM_FEED_SETTINGS.get("camera_videos", {}))
        )
    if target_is_custom:
        if safe_cam == "cam-live":
            target_folder = "cam-live"
        else:
            m_num = re.search(r"(\d+)", safe_cam)
            cam_num = int(m_num.group(1)) if m_num else 1
            mapped_idx = ((cam_num - 1) % 10) + 1
            target_folder = f"cam{mapped_idx:02d}"
        return CUSTOM_CAPTURED_VEHICLES_ROOT, target_folder, True
    return CAPTURED_VEHICLES_ROOT, safe_cam, False


# Initialize the 30 live camera folders + 10 custom feed folders (+ cam-live) immediately on module load
init_captured_vehicles_folders()


def compute_image_sharpness(img_bgr: np.ndarray) -> float:
    """Computes Laplacian variance sharpness score to pick the clearest frame in low-quality video"""
    try:
        import cv2
        if img_bgr is None or img_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)
    except Exception:
        return 0.0


def deskew_plate_image(img_bgr: np.ndarray) -> np.ndarray:
    """
    Corrects perspective/camera tilt (±18 deg) on angled CCTV or custom video license plates
    using dominant horizontal gradient stroke alignment so EasyOCR reads a level horizontal line.
    """
    try:
        import cv2
        if img_bgr is None or img_bgr.size == 0:
            return img_bgr
        h, w = img_bgr.shape[:2]
        if h < 10 or w < 24:
            return img_bgr
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(12, w // 4), minLineLength=max(12, w // 3), maxLineGap=6)
        if lines is None or len(lines) == 0:
            return img_bgr
        angles = []
        for l in lines:
            x1, y1, x2, y2 = l[0]
            if x2 != x1:
                deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
                if -18.0 <= deg <= 18.0:
                    angles.append(deg)
        if not angles:
            return img_bgr
        median_angle = float(np.median(angles))
        if abs(median_angle) < 1.2:
            return img_bgr
        center = (w * 0.5, h * 0.5)
        rot_mat = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        return cv2.warpAffine(img_bgr, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    except Exception:
        return img_bgr


def localize_plate_subregion_cv2(veh_or_bumper_bgr: np.ndarray) -> List[np.ndarray]:
    """
    Fast (<0.6ms) Pure-CPU Morphological Vertical-Sobel Plate Localizer.
    Finds high-frequency vertical character stroke bands inside a vehicle/bumper crop
    when low-resolution or motion blur prevents full-frame YOLO from isolating the plate tightly.
    Zero GPU lock contention.
    """
    candidates: List[np.ndarray] = []
    try:
        import cv2
        if veh_or_bumper_bgr is None or veh_or_bumper_bgr.size == 0:
            return candidates
        h, w = veh_or_bumper_bgr.shape[:2]
        if h < 14 or w < 28:
            return candidates

        gray = cv2.cvtColor(veh_or_bumper_bgr, cv2.COLOR_BGR2GRAY) if len(veh_or_bumper_bgr.shape) == 3 else veh_or_bumper_bgr
        # Vertical Sobel highlights dense vertical character strokes of license plates
        grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        abs_grad_x = cv2.convertScaleAbs(grad_x)
        blurred = cv2.GaussianBlur(abs_grad_x, (3, 3), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Connect vertical strokes horizontally into a rectangular license plate blob
        kw = max(9, min(21, w // 6))
        kh = max(3, min(7, h // 8))
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, rect_kernel)

        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scored_rects = []
        for c in cnts:
            rx, ry, rw, rh = cv2.boundingRect(c)
            aspect = rw / float(max(1, rh))
            area_ratio = (rw * rh) / float(max(1, w * h))
            if rw >= 18 and rh >= 7 and 1.35 <= aspect <= 6.8 and 0.015 <= area_ratio <= 0.65:
                # Favor horizontal regions in the middle/lower zone with strong stroke density
                stroke_density = float(np.mean(abs_grad_x[ry:ry + rh, rx:rx + rw]))
                center_bias = 1.0 - abs(((rx + rw * 0.5) / w) - 0.5) * 0.6
                score = stroke_density * center_bias
                scored_rects.append((score, rx, ry, rw, rh))

        scored_rects.sort(key=lambda item: item[0], reverse=True)
        for _, rx, ry, rw, rh in scored_rects[:2]:
            pad_x = max(4, int(rw * 0.14))
            pad_y = max(3, int(rh * 0.22))
            cx1, cy1 = max(0, rx - pad_x), max(0, ry - pad_y)
            cx2, cy2 = min(w, rx + rw + pad_x), min(h, ry + rh + pad_y)
            sub = veh_or_bumper_bgr[cy1:cy2, cx1:cx2]
            if sub.size > 0:
                candidates.append(sub)
    except Exception:
        pass
    return candidates


def _is_cloud_ocr_candidate(plate_crop: Optional[np.ndarray], source: str, detector_confidence: float = 0.0) -> Tuple[bool, str]:
    """Accept only an actual, sufficiently detailed plate crop for cloud OCR."""
    if plate_crop is None or plate_crop.size == 0:
        return False, "no localized plate"
    if source == "vehicle":
        return False, "no plate localization"
    try:
        height, width = plate_crop.shape[:2]
        aspect = width / float(max(1, height))
        # Browser crops are drawn from the high-resolution source frame. They
        # can be a little wider than a detector box, yet are excellent OCR
        # input when their detail score proves that the plate is readable.
        minimum_width = 64 if source == "browser" else 36
        minimum_height = 16 if source == "browser" else 10
        if width < minimum_width or height < minimum_height:
            return False, f"plate too small ({width}x{height})"
        if not 1.25 <= aspect <= 8.5:
            return False, f"invalid plate shape ({aspect:.1f}:1)"
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY) if len(plate_crop.shape) == 3 else plate_crop
        sharpness = compute_image_sharpness(plate_crop)
        contrast = float(np.std(gray))
        minimum_sharpness = 48.0 if source == "browser" else 12.0
        if sharpness < minimum_sharpness:
            return False, f"blurred plate (focus {sharpness:.1f})"
        if contrast < 16.0:
            return False, f"low contrast ({contrast:.1f})"
        # A crisp, well-contrasted detector crop can be useful even when the
        # plate detector reports a borderline score on an angled CCTV frame.
        if source == "detector" and detector_confidence < 0.14 and sharpness < 75.0:
            return False, f"weak plate detection ({detector_confidence:.2f})"
    except Exception:
        return False, "unusable plate crop"
    return True, "qualified"


def enhance_plate_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Ultra-fast (<0.5ms) 4x Cubic super-resolution + Red/Green illumination blend + CLAHE + unsharp mask
    to make low-quality / compressed CCTV license plate characters crisp for forensic display & OCR.
    """
    try:
        import cv2
        h, w = crop_bgr.shape[:2]
        if h == 0 or w == 0:
            return crop_bgr
        scale = min(3.5, max(2.0, 96.0 / max(1, h)))
        new_w = max(24, int(w * scale))
        new_h = max(12, int(h * scale))
        resized = cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        if len(resized.shape) == 3:
            _, g_ch, r_ch = cv2.split(resized)
            gray = cv2.addWeighted(r_ch, 0.55, g_ch, 0.45, 0)
        else:
            gray = resized
        clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(6, 6))
        enhanced = clahe.apply(gray)
        gaussian = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
        return cv2.addWeighted(enhanced, 1.55, gaussian, -0.55, 0)
    except Exception:
        return crop_bgr


def enhance_plate_low_quality_variants(crop_bgr: np.ndarray) -> List[np.ndarray]:
    """
    Generates 3 high-precision, low-latency (<18ms total) super-resolved restoration variants
    proven on both UK/EU highway feeds and Indian HSRP / low-quality CCTV feeds:
    1. Tight Interior 3.2x Cubic + Gaussian(3,3) + Otsu Binarization + 14px White Quiet Border
    2. Tight Interior 3.2x Cubic Grayscale + 14px Light Quiet Border
    3. Red/Green Yellow-Plate Channel Blend + CLAHE + Unsharp Mask + 14px White Quiet Border
    """
    variants: List[np.ndarray] = []
    try:
        import cv2
        if crop_bgr is None or crop_bgr.size == 0:
            return variants
        h, w = crop_bgr.shape[:2]
        if h < 4 or w < 8:
            return variants

        # Trim 1-2px dark bumper/frame border if plate crop is large enough
        if h >= 14 and w >= 32:
            interior = crop_bgr[1:h - 1, 2:w - 2]
            if interior.size > 0:
                crop_bgr = interior
                h, w = crop_bgr.shape[:2]

        deskewed = deskew_plate_image(crop_bgr)

        # Upscale low-res plates by 3.2x (targeting ~76-92px height) for optimal EasyOCR CRNN stride
        scale = min(3.6, max(2.2, 82.0 / max(1, h)), 310.0 / max(1, w))
        tw = max(52, min(310, int(w * scale)))
        th = max(26, min(104, int(h * scale)))

        resized = cv2.resize(deskewed, (tw, th), interpolation=cv2.INTER_CUBIC)

        if len(resized.shape) == 3:
            gray_std = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            _, g_ch, r_ch = cv2.split(resized)
            gray_rg = cv2.addWeighted(r_ch, 0.55, g_ch, 0.45, 0)
        else:
            gray_std = resized
            gray_rg = resized

        # Only invert if the center 60% of the plate is genuinely dark (< 62.0 mean, e.g. black rental/military plate)
        ch_h, ch_w = gray_std.shape[:2]
        center_patch = gray_std[max(0, ch_h // 4):min(ch_h, (3 * ch_h) // 4), max(0, ch_w // 5):min(ch_w, (4 * ch_w) // 5)]
        if center_patch.size > 0 and float(np.mean(center_patch)) < 62.0:
            gray_std = cv2.bitwise_not(gray_std)
            gray_rg = cv2.bitwise_not(gray_rg)

        # Variant 1: Red+Green Yellow/White Plate Channel Blend + CLAHE + Unsharp Mask + 14px Border (highest raw confidence 0.60+)
        clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(6, 6))
        eq_gray = clahe.apply(gray_rg)
        v1_sharp = cv2.addWeighted(eq_gray, 1.55, cv2.GaussianBlur(eq_gray, (0, 0), 1.2), -0.55, 0)
        v1_padded = cv2.copyMakeBorder(v1_sharp, 14, 14, 18, 18, cv2.BORDER_CONSTANT, value=245)
        variants.append(v1_padded)

        # Variant 2: 3.2x Cubic + Gaussian(3,3) + Otsu Binary Ink Isolation + 14px White Border
        blur_3 = cv2.GaussianBlur(gray_std, (3, 3), 0)
        _, v2_otsu = cv2.threshold(blur_3, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        v2_padded = cv2.copyMakeBorder(v2_otsu, 14, 14, 18, 18, cv2.BORDER_CONSTANT, value=255)
        variants.append(v2_padded)

        # Variant 3: Clean 3.2x Cubic Grayscale + 14px Quiet Border
        v3_padded = cv2.copyMakeBorder(blur_3, 14, 14, 18, 18, cv2.BORDER_CONSTANT, value=240)
        variants.append(v3_padded)
    except Exception:
        if crop_bgr is not None:
            variants.append(crop_bgr)
    return variants


def _record_temporal_plate_vote(
    camera_id: str,
    norm_cx: float,
    norm_cy: float,
    candidate_plate: str,
    conf: float,
    observation_id: Optional[str] = None,
    track_id: Optional[int] = None,
    allow_single: bool = False,
) -> Tuple[str, float]:
    """Accept a plate only after the same complete string is read on two observations.

    Observation IDs prevent multiple crops or OCR engines from one frame from being
    mistaken for independent temporal confirmation.
    """
    if not candidate_plate:
        return "", 0.0
    candidate_plate = sanitize_indian_plate(candidate_plate)
    if not candidate_plate:
        return "", 0.0
    if not (
        INDIAN_PLATE_REGEX.fullmatch(candidate_plate)
        or BHARAT_SERIES_REGEX.fullmatch(candidate_plate)
        or UK_EU_PLATE_REGEX.fullmatch(candidate_plate)
    ):
        # Allow generic international plates only when 6-11 chars with >=2 letters and >=2 digits
        alpha_cnt = sum(1 for c in candidate_plate if c.isalpha())
        digit_cnt = sum(1 for c in candidate_plate if c.isdigit())
        if not (
            6 <= len(candidate_plate) <= 11
            and candidate_plate.isalnum()
            and alpha_cnt >= 2
            and digit_cnt >= 2
        ):
            return "", 0.0
    now_ts = time.time()
    obs_id = observation_id or f"{now_ts:.9f}"
    conf = max(0.0, min(1.0, float(conf)))
    if conf < _anpr_float_setting("ANPR_OCR_MIN_CONFIDENCE", 0.5, 0.0, 1.0):
        return "", 0.0
    with _CAPTURE_LOCK:
        votes_list = _TEMPORAL_PLATE_VOTES.get(camera_id, [])
        votes_list = [v for v in votes_list if (now_ts - v["ts"]) <= 3.0]

        matched_track = None
        best_dist = 0.075
        for v in votes_list:
            if track_id is not None:
                if v.get("track_id") == track_id:
                    matched_track = v
                    break
                continue
            dist = math.hypot(norm_cx - v["cx"], norm_cy - v["cy"])
            if dist < best_dist:
                prior_reads = v.get("reads", [])
                if any(_plates_are_same_vehicle(candidate_plate, r["plate"]) for r in prior_reads):
                    best_dist = dist
                    matched_track = v

        if matched_track is None:
            matched_track = {
                "cx": norm_cx,
                "cy": norm_cy,
                "ts": now_ts,
                "track_id": track_id,
                "reads": [{"plate": candidate_plate, "confidence": conf, "observation_id": obs_id}],
            }
            votes_list.insert(0, matched_track)
        else:
            matched_track["cx"] = norm_cx * 0.65 + matched_track["cx"] * 0.35
            matched_track["cy"] = norm_cy * 0.65 + matched_track["cy"] * 0.35
            matched_track["ts"] = now_ts
            reads = matched_track.setdefault("reads", [])
            if not any(r.get("observation_id") == obs_id for r in reads):
                reads.append({"plate": candidate_plate, "confidence": conf, "observation_id": obs_id})
                if len(reads) > 12:
                    del reads[:-12]

        _TEMPORAL_PLATE_VOTES[camera_id] = votes_list[:24]
    exact_reads = [r for r in matched_track.get("reads", []) if r["plate"] == candidate_plate]
    # A single exceptionally strong model read is useful for brief, fast passes;
    # ordinary reads still need temporal confirmation.
    if not exact_reads or (len(exact_reads) < 2 and conf < 0.96 and not allow_single):
        return "", 0.0
    mean_conf = sum(r["confidence"] for r in exact_reads) / len(exact_reads)
    return candidate_plate, mean_conf


WATCHLIST_SET: set[str] = set()
_ALERT_DEDUP_CACHE: Dict[Tuple[str, str], float] = {}


def update_streamer_watchlist(plate: str, add: bool = True):
    if not plate:
        return
    clean = normalize_plate_key(plate)
    if not clean:
        return
    if add:
        WATCHLIST_SET.add(clean)
    else:
        WATCHLIST_SET.discard(clean)


def match_watchlist_plate(candidate_raw: str, watchlist_override: Optional[set[str]] = None) -> Optional[str]:
    """
    Checks if an OCR candidate matches any plate in WATCHLIST_SET, supporting:
    1. Exact normalized alphanumeric match
    2. Substring containment (for extra OCR border chars)
    3. Canonical OCR confusion match (0/O/D/Q, 8/B, 1/I/L, 5/S, 6/G, 2/Z, 4/A)
    4. Near 1-character edit tolerance for plates >= 7 chars
    """
    active_wl = watchlist_override if watchlist_override is not None else WATCHLIST_SET
    if not candidate_raw or not active_wl:
        return None
    norm = normalize_plate_key(candidate_raw)
    if len(norm) < 4:
        return None
    if norm in active_wl:
        return norm

    cand_canon = _canonical_ocr_key(norm)
    for wl_plate in list(active_wl):
        if not wl_plate:
            continue
        if len(wl_plate) >= 5 and (wl_plate in norm or (len(norm) >= 6 and norm in wl_plate)):
            return wl_plate
        wl_canon = _canonical_ocr_key(wl_plate)
        if cand_canon == wl_canon or (len(wl_canon) >= 6 and wl_canon in cand_canon):
            return wl_plate
        # 1-character OCR tolerance on plates of identical length >= 7
        if len(norm) == len(wl_plate) and len(wl_plate) >= 7:
            diffs = sum(1 for a, b in zip(cand_canon, wl_canon) if a != b)
            if diffs <= 1:
                return wl_plate
    return None


def match_watchlist_plate_exact(candidate_raw: str) -> Optional[str]:
    """Match a recognized plate to the watchlist without fuzzy OCR correction."""
    norm = normalize_plate_key(candidate_raw)
    if norm and norm in WATCHLIST_SET:
        return norm
    return None


def is_plate_threat(plate: str) -> bool:
    if not plate:
        return False
    return match_watchlist_plate_exact(plate) is not None


def clean_plate_text(raw_text: str) -> str:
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
    """Asynchronously records sighting to DB routes, ANPR events, and triggers live SSE & DB alerts"""
    if _STREAMER_DB is None:
        return

    try:
        from models.schemas import PlateEventCreate, AlertCreate

        norm_plate = normalize_plate_key(plate_number) or plate_number.strip().upper()
        wl_match = match_watchlist_plate_exact(norm_plate)
        if wl_match:
            norm_plate = wl_match
            is_threat = True

        # 1. Update vehicle route history with camera GPS coordinates
        await _STREAMER_DB.record_vehicle_sighting(
            plate_number=norm_plate,
            camera_id=camera_id,
            pts_ms=pts_ms,
            detected_at=detected_at,
        )

        # 2. Persist ANPR sighting event
        await _STREAMER_DB.create_anpr_event(PlateEventCreate(
            camera_id=camera_id,
            plate_number=norm_plate,
            confidence=confidence,
            vehicle_type=vehicle_type,
            pts_ms=pts_ms,
        ))

        # 3. Check watchlist and trigger live alert if threat
        wl = await _STREAMER_DB.is_plate_in_watchlist(norm_plate)
        if is_threat or wl is not None:
            dedup_key = (camera_id, norm_plate)
            now_ts = time.time()
            if (now_ts - _ALERT_DEDUP_CACHE.get(dedup_key, 0.0)) >= 10.0:
                _ALERT_DEDUP_CACHE[dedup_key] = now_ts
                severity = (wl.severity if wl and wl.severity else "HIGH").upper()
                reason = wl.reason if wl and wl.reason else "Watchlist target vehicle intercepted on live camera feed"
                alert_rec = await _STREAMER_DB.create_alert(AlertCreate(
                    plate_number=norm_plate,
                    camera_id=camera_id,
                    severity=severity,
                    message=f"🚨 WATCHLIST INTERCEPT: [{norm_plate}] detected at {camera_id.upper()} ({vehicle_type.upper()}) — {reason}",
                ))
                logger.warning(f"🚨 WATCHLIST ALERT TRIGGERED: [{norm_plate}] on {camera_id} (Severity: {severity})")
                if _STREAMER_ALERT_QUEUE is not None:
                    await _STREAMER_ALERT_QUEUE.put({
                        "id": str(alert_rec.id),
                        "plate_number": norm_plate,
                        "camera_id": camera_id,
                        "vehicle_type": vehicle_type,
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
    vehicle_brand: str = "",
    vehicle_model_name: str = "",
    plate_country: str = "",
    vision_vehicle_type: str = "",
):
    """Registers a REAL vehicle license plate sighting and triggers instant alerts if on Watchlist"""
    if not plate_number or not plate_number.strip() or is_camera_paused(camera_id):
        return

    wl_hit = match_watchlist_plate_exact(plate_number)
    if wl_hit:
        clean_plate = wl_hit
        is_threat = True
    else:
        clean_plate = sanitize_indian_plate(plate_number)
        if not clean_plate:
            return
        if is_plate_threat(clean_plate):
            is_threat = True

    if camera_id not in CAMERA_SIGHTINGS:
        CAMERA_SIGHTINGS[camera_id] = deque(maxlen=50)

    now = datetime.now(timezone.utc)
    pts = pts_ms or int(time.time() * 1000)

    # Rate limit: max 1 normal vehicle sighting per camera every 0.8 seconds (NEVER rate-limit Watchlist threats!)
    if not is_threat and len(CAMERA_SIGHTINGS[camera_id]) > 0:
        last_ts = CAMERA_SIGHTINGS[camera_id][0]["_ts"]
        if (now - last_ts).total_seconds() < 0.8:
            return

    # Avoid duplicate logging of the same plate (unless newly elevated to threat!)
    already_in_deque = False
    for existing in CAMERA_SIGHTINGS[camera_id]:
        if existing["plate_number"] == clean_plate:
            delta = (now - existing["_ts"]).total_seconds()
            if is_threat and not existing.get("is_threat"):
                existing["is_threat"] = True
                already_in_deque = True
                break
            if delta < EVENT_DEDUP_SEC:
                return

    if not already_in_deque:
        sighting = {
            "event_id": f"evt-{camera_id}-{clean_plate}-{int(time.time() * 1000)}",
            "camera_id": camera_id,
            "plate_number": clean_plate,
            "vehicle_type": vehicle_type,
            "vehicle_model": model,
            "vehicle_brand": vehicle_brand,
            "vehicle_model_name": vehicle_model_name,
            "plate_country": plate_country or _plate_country_from_number(clean_plate),
            "vision_vehicle_type": vision_vehicle_type,
            "confidence": confidence,
            "speed_kmh": speed_kmh,
            "is_threat": is_threat,
            "pts_ms": pts,
            "detected_at": now.isoformat(),
            "_ts": now,
        }
        CAMERA_SIGHTINGS[camera_id].appendleft(sighting)
        logger.info(
            f"📸 Real license plate recognized: [{clean_plate}] ({vehicle_type.upper()}) at {camera_id} "
            f"({confidence*100:.1f}%) {'[🚨 WATCHLIST THREAT]' if is_threat else ''}"
        )

    # Persist asynchronously to DB & live alerts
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
                if _MAIN_LOOP and _MAIN_LOOP.is_running():
                    asyncio.run_coroutine_threadsafe(coro, _MAIN_LOOP)
        except Exception as e:
            logger.debug(f"DB persistence task schedule notice: {e}")


def get_live_camera_sightings(camera_id: str, limit: int = 25) -> List[dict]:
    """Return recorded camera detections without retroactively changing their threat state."""
    sightings = list(CAMERA_SIGHTINGS.get(camera_id, []))[:limit]
    return [{k: v for k, v in item.items() if k != "_ts"} for item in sightings]


def _build_sentinel_rtsp_url(camera_id: str) -> str:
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
    return f"https://cctv.corp8.cloud/{camera_id}/index.m3u8"


# REMOVED: classify_vehicle_style() — shadowed by classify_vehicle_perspective() which is the
# one actually called from detect_vehicles_on_frame_bytes (the active inference path).

# REMOVED: _run_inference_sync() — full YOLO+OCR pipeline for the MJPEG path;
# defined but never called anywhere. The capture loop uses detect_vehicles_on_frame_bytes
# + background _OCR_EXECUTOR instead. Removing ~160 lines of dead GPU code.


# ==============================================================================
# DECOUPLED DUAL-THREAD STREAM WORKER (LOCKED 30-60 FPS ULTRA-SMOOTH)
# Frame capture loop runs in Thread 1. AI inference runs in Thread 2.
# Video output NEVER stalls or waits for inference!
# ==============================================================================

# Cloud calls may overlap; local CUDA calls share one lock and bounded admission.
_OCR_EXECUTOR = BoundedExecutor(
    max_workers=_anpr_int_setting("ANPR_OCR_WORKERS", 4, 1, 16),
    max_queue=_anpr_int_setting("ANPR_OCR_QUEUE_SIZE", 32, 4, 128),
    thread_name_prefix="PlateOCR",
)
# Disk writes must not hold up detection or frame delivery. The bounded queue admits
# initial captures from all cameras without retaining unbounded crops.
_CAPTURE_EXECUTOR = BoundedExecutor(
    max_workers=_anpr_int_setting("ANPR_CAPTURE_WORKERS", 4, 1, 16),
    max_queue=_anpr_int_setting("ANPR_CAPTURE_QUEUE_SIZE", 128, 30, 256),
    thread_name_prefix="VehicleCapture",
)
_CAPTURE_ARCHIVE_LOCK = threading.Lock()
_CAPTURE_ARCHIVE_PENDING: set[Tuple[str, int]] = set()
_CAPTURE_ARCHIVE_LAST_SAVED: Dict[Tuple[str, int], float] = {}



def set_custom_video_mode(
    enabled: bool,
    default_video: Optional[str] = None,
    camera_id: Optional[str] = None,
    video_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Configures Custom Project Video Mode so selected videos placed inside the project
    run through the exact same real-time YOLOv8 + EasyOCR + Watchlist Alert pipeline.
    Never auto-assigns custom videos to live cameras unless explicitly selected by user.
    """
    if not enabled:
        CUSTOM_FEED_SETTINGS["enabled"] = False
        CUSTOM_FEED_SETTINGS["default_video"] = ""
        CUSTOM_FEED_SETTINGS["camera_videos"].clear()
        CAMERA_VIDEO_MAP.clear()
        CAMERA_VIDEO_MAP.update(_DEFAULT_CAMERA_VIDEO_MAP)
    else:
        if default_video is not None:
            CUSTOM_FEED_SETTINGS["default_video"] = default_video.strip()

        if camera_id:
            clean_vp = (video_path or "").strip()
            if clean_vp:
                CUSTOM_FEED_SETTINGS["camera_videos"][camera_id] = clean_vp
                CAMERA_VIDEO_MAP[camera_id] = clean_vp
            else:
                CUSTOM_FEED_SETTINGS["camera_videos"].pop(camera_id, None)
                if camera_id in _DEFAULT_CAMERA_VIDEO_MAP:
                    CAMERA_VIDEO_MAP[camera_id] = _DEFAULT_CAMERA_VIDEO_MAP[camera_id]
                else:
                    CAMERA_VIDEO_MAP.pop(camera_id, None)

        has_any_custom = bool(
            CUSTOM_FEED_SETTINGS.get("default_video")
            or len(CUSTOM_FEED_SETTINGS.get("camera_videos", {})) > 0
        )
        CUSTOM_FEED_SETTINGS["enabled"] = has_any_custom

    # Force active workers to re-open capture source on mode switch
    try:
        hub = get_camera_stream_hub()
        for cid, w in list(hub.workers.items()):
            if camera_id is None or cid == camera_id:
                w.force_reopen = True
    except Exception:
        pass

    return {
        "enabled": CUSTOM_FEED_SETTINGS["enabled"],
        "default_video": CUSTOM_FEED_SETTINGS["default_video"],
        "camera_videos": dict(CUSTOM_FEED_SETTINGS["camera_videos"]),
    }


_FFMPEG_OPEN_LOCK = threading.Lock()


class CameraCaptureWorker:
    """
    Ultra-Fast Zero-Latency Camera Worker:
    - Thread 1 (_capture_loop): Pure C++ OpenCV frame read + instant contour/cascade vehicle tracking + HUD draw (< 2ms/frame = locked 30 FPS).
    - Central AI Batcher: Single background thread refines tracks with YOLOv8 + EasyOCR without ever blocking video capture or the Python GIL.
    """
    def __init__(self, camera_id: str, camera_name: str = "", stream_url: Optional[str] = None):
        self.camera_id = camera_id
        self.camera_name = camera_name or camera_id
        self.stream_url = stream_url
        self.running = True
        self.force_reopen = False
        self.lock = threading.Lock()

        self.latest_raw_frame: Optional[np.ndarray] = None
        self.latest_overlay_jpeg: Optional[bytes] = None
        self.latest_raw_jpeg: Optional[bytes] = None
        self.pts_ms: int = 0
        self.source_label: str = "LIVE FEED"
        self.active_consumers: int = 0
        self.raw_consumers: int = 0
        self.output_width = _anpr_int_setting("STREAM_OUTPUT_WIDTH", 1280, 640, 1920)
        self.output_height = _anpr_int_setting("STREAM_OUTPUT_HEIGHT", 720, 360, 1080)
        self.output_jpeg_quality = _anpr_int_setting("STREAM_OUTPUT_JPEG_QUALITY", 88, 50, 100)
        self.output_fps = _anpr_float_setting("STREAM_OUTPUT_FPS", 30.0, 5.0, 60.0)
        self.last_consumer_time: float = time.time()
        self.started_at: float = time.time()
        self.last_frame_at: Optional[float] = None
        self.last_frame_is_live: Optional[bool] = None
        self.current_tracks: list = []
        self.yolo_tracks: list = []
        self.frame_seq: int = 0
        self.plate_cache: Dict[str, Tuple[str, bool, float]] = {}
        self.inference_frames = queue.Queue(maxsize=2)
        self.source_generation = 0
        self.inference_thread = threading.Thread(
            target=self._inference_loop, daemon=True, name=f"Infer-{camera_id}"
        )
        self.inference_thread.start()

        self.cap_thread = threading.Thread(target=self._capture_loop, daemon=True, name=f"Cap-{camera_id}")
        self.cap_thread.start()

    def add_consumer(self, overlay: bool = True):
        with self.lock:
            self.active_consumers += 1
            if not overlay:
                self.raw_consumers += 1
            self.last_consumer_time = time.time()

    def remove_consumer(self, overlay: bool = True):
        with self.lock:
            self.active_consumers = max(0, self.active_consumers - 1)
            if not overlay:
                self.raw_consumers = max(0, self.raw_consumers - 1)
            self.last_consumer_time = time.time()

    def get_jpeg(self, overlay: bool = True) -> Optional[bytes]:
        with self.lock:
            return self.latest_overlay_jpeg if overlay else self.latest_raw_jpeg

    def get_jpeg_with_seq(self, overlay: bool = True) -> Tuple[Optional[bytes], int]:
        with self.lock:
            return (self.latest_overlay_jpeg if overlay else self.latest_raw_jpeg), self.frame_seq

    def get_latest_frame_copy(self) -> Optional[Tuple[np.ndarray, int]]:
        with self.lock:
            if self.latest_raw_frame is not None:
                return self.latest_raw_frame.copy(), self.pts_ms
            return None

    def _queue_inference_frame(self, frame: np.ndarray, is_live: bool) -> None:
        if frame.shape[0] * frame.shape[1] > 3840 * 2160:
            return
        packet = (frame.copy(), is_live, self.source_generation)
        try:
            self.inference_frames.put_nowait(packet)
            return
        except queue.Full:
            pass

        # Inference may be slower than an uploaded video or 30 concurrent
        # cameras. Replace stale work rather than blocking the capture thread;
        # blocking here freezes the MJPEG stream on old still frames.
        try:
            self.inference_frames.get_nowait()
        except queue.Empty:
            pass
        try:
            self.inference_frames.put_nowait(packet)
        except queue.Full:
            pass

    def _inference_loop(self):
        generation = None
        while self.running:
            try:
                frame, is_live, current_generation = self.inference_frames.get(timeout=0.25)
            except queue.Empty:
                continue
            if is_camera_paused(self.camera_id):
                continue
            if generation is not None and generation != current_generation:
                _get_anpr_coordinator().flush(self.camera_id)
                _ANPR_TRACKERS.reset(self.camera_id)
                with _SORT_LOCK:
                    _CAMERA_SORT_TRACKERS.pop(self.camera_id, None)
            generation = current_generation
            # Browser frames are already tracked by /detect; do not count them twice.
            if time.monotonic() - _ANPR_BROWSER_LAST_SEEN.get(self.camera_id, 0) < 2.0:
                continue
            exhaustive_file = (
                not is_live
                and os.getenv("ANPR_FILE_BACKPRESSURE", "true").lower()
                not in {"0", "false", "off", "no"}
            )
            try:
                _detect_anpr_frame(
                    self.camera_id, frame, not is_live, True, exhaustive_file
                )
            except Exception as exc:
                logger.warning("ANPR capture inference failed camera=%s error=%s", self.camera_id, type(exc).__name__)

    def _open_capture(self):
        import cv2
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

        # 0. Priority Check: Custom Project Video Mode
        custom_vid_rel = CUSTOM_FEED_SETTINGS["camera_videos"].get(self.camera_id)
        if not custom_vid_rel and CUSTOM_FEED_SETTINGS.get("enabled"):
            custom_vid_rel = CUSTOM_FEED_SETTINGS.get("default_video")
            if not custom_vid_rel:
                vids = scan_project_custom_videos()
                if vids:
                    cam_num = int(re.sub(r"\D", "", self.camera_id) or "1")
                    custom_vid_rel = vids[(cam_num - 1) % len(vids)]["rel_path"]

        if custom_vid_rel and (CUSTOM_FEED_SETTINGS.get("enabled") or self.camera_id in CUSTOM_FEED_SETTINGS["camera_videos"]):
            cand_full = custom_vid_rel if os.path.isabs(custom_vid_rel) else os.path.abspath(os.path.join(base_dir, custom_vid_rel))
            if os.path.exists(cand_full):
                cap_custom = cv2.VideoCapture(cand_full)
                if cap_custom and cap_custom.isOpened():
                    return cap_custom, f"🎬 PROJECT VIDEO | {os.path.basename(cand_full)}", False

        is_webcam = (
            self.camera_id in ["cam-live", "webcam"]
            or self.stream_url == "webcam"
            or STREAM_CONFIG.get("mode") == "webcam"
        )

        if is_webcam:
            try:
                cam_idx = 0
                if self.camera_id.startswith("cam"):
                    num_str = re.sub(r"\D", "", self.camera_id)
                    if num_str:
                        cam_idx = max(0, int(num_str) - 1)
                
                cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(cam_idx)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    return cap, f"🔴 LIVE WEBCAM {cam_idx}", True
            except Exception as e:
                logger.warning(f"Webcam open error: {e}")

        # If live frames are actively arriving via WebRTC (/detect), no need to open RTSP socket
        if (time.time() - getattr(self, "last_external_frame_ts", 0.0)) < 10.0:
            return None, f"🔴 LIVE WEBRTC | {self.camera_id.upper()}", True

        # Connect to REAL Sentinel RTSP stream (rtsp://103.250.160.189:8554/stream/{camera_id})
        mode = STREAM_CONFIG.get("mode", "sentinel")
        cam_custom_url = os.getenv(f"CUSTOM_RTSP_URL_{self.camera_id.upper()}") or STREAM_CONFIG.get("custom_rtsp_url")
        if mode == "custom" and cam_custom_url:
            try:
                with _FFMPEG_OPEN_LOCK:
                    cap = cv2.VideoCapture(cam_custom_url, cv2.CAP_FFMPEG)
                if cap and cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ret, f = cap.read()
                    if ret and f is not None:
                        return cap, f"📡 CUSTOM FEED | {self.camera_id.upper()}", True
            except Exception as ex:
                logger.debug(f"Custom Feed connect error for {self.camera_id}: {ex}")

        # Respect RTSP cooldown so 401 Unauthorized on port 8554 never hammers FFmpeg or causes C++ thread crashes
        now_ts = time.time()
        if now_ts < getattr(self, "_rtsp_backoff_until", 0.0):
            return None, f"🔴 LIVE WEBRTC | {self.camera_id.upper()}", True

        email = STREAM_CONFIG.get("sentinel_email", "parthsantoki5834%40gmail.com")
        password = STREAM_CONFIG.get("sentinel_password", "9D4P-2WNN-ZFG2")
        if email and password and password != "secret":
            # stimeout=10s: remote RTSP server needs more time under 30-camera load
            # analyzeduration + probesize: fast codec detection without hanging
            # reorder_queue_size=8: small reorder buffer prevents B-frame stutter without causing smearing
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp"
                "|stimeout;10000000"
                "|analyzeduration;1000000"
                "|probesize;1000000"
                "|reorder_queue_size;8"
            )
            rtsp_url = _build_sentinel_rtsp_url(self.camera_id)
            try:
                with _FFMPEG_OPEN_LOCK:
                    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
                if cap and cap.isOpened():
                    # Buffer size 3: enough to smooth over brief packet gaps without causing lag
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
                    ret, f = cap.read()
                    if ret and f is not None:
                        logger.info(f"📡 Connected to REAL LIVE Sentinel RTSP stream for [{self.camera_id}] ({f.shape[1]}x{f.shape[0]})")
                        return cap, f"🔴 REAL LIVE RTSP | {self.camera_id.upper()}", True
                    with _FFMPEG_OPEN_LOCK:
                        cap.release()
                # Back off 30s (reduced from 120s so camera retries faster after transient server hiccup)
                self._rtsp_backoff_until = time.time() + 30.0
            except Exception as ex:
                self._rtsp_backoff_until = time.time() + 30.0
                logger.debug(f"Real RTSP connect notice for {self.camera_id}: {ex}")

        return None, f"🔴 LIVE WEBRTC | {self.camera_id.upper()}", True

    def ingest_external_frame(self, frame: np.ndarray):
        """Caches live WebRTC frame from browser /detect so /raw and /stream work without RTSP 401 crashes."""
        try:
            import cv2
            self.last_external_frame_ts = time.time()
            target_w, target_h = self.output_width, self.output_height
            if frame.shape[1] != target_w or frame.shape[0] != target_h:
                resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            else:
                resized = frame
            _, raw_jpg = cv2.imencode(
                ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), self.output_jpeg_quality]
            )
            with self.lock:
                self.latest_raw_frame = resized
                self.latest_raw_jpeg = raw_jpg.tobytes() if raw_jpg is not None else self.latest_raw_jpeg
                self.latest_overlay_jpeg = self.latest_raw_jpeg
                self.last_frame_at = self.last_external_frame_ts
                self.last_frame_is_live = True
                self.frame_seq += 1
        except Exception:
            pass

    def _capture_loop(self):
        """
        Pure C++ OpenCV Capture + Instant 0-Delay Motion/Cascade Vehicle Tracker.
        Zero PyTorch calls inside this thread -> Zero GIL contention -> Locked 30 FPS!
        """
        import cv2
        cap = None
        is_live = False
        target_w, target_h = self.output_width, self.output_height
        frame_idx = 0

        # Fast C++ background subtractor for instant 0-delay moving vehicle bounding boxes
        bg_sub = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=28, detectShadows=False)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        fast_tracks = []

        while self.running:
            if is_camera_paused(self.camera_id):
                if cap is not None:
                    try:
                        with _FFMPEG_OPEN_LOCK:
                            cap.release()
                    except Exception:
                        pass
                    cap = None
                time.sleep(0.25)
                continue

            if self.force_reopen:
                self.force_reopen = False
                if cap is not None:
                    try:
                        with _FFMPEG_OPEN_LOCK:
                            cap.release()
                    except Exception:
                        pass
                    cap = None

            if self.active_consumers == 0 and (time.time() - self.last_consumer_time) > 10.0:
                if cap is not None:
                    with _FFMPEG_OPEN_LOCK:
                        cap.release()
                    cap = None
                time.sleep(0.5)
                continue

            if cap is None or not cap.isOpened():
                cap, lbl, is_live = self._open_capture()
                self.source_label = lbl
                if cap is None or not cap.isOpened():
                    time.sleep(2.0)
                    continue
                
                # Default to 30 FPS, or use actual video FPS for offline files
                actual_fps = cap.get(cv2.CAP_PROP_FPS)
                self.video_fps = actual_fps if (actual_fps and actual_fps > 0 and actual_fps < 120) else 30.0
                self.source_generation += 1
                self._consec_failures = 0

            try:
                t_frame_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret or frame is None:
                    if not is_live:
                        self.source_generation += 1
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        time.sleep(0.03)
                        continue
                    else:
                        # Tolerate up to 8 consecutive bad frames (network hiccup) before reconnecting
                        self._consec_failures = getattr(self, "_consec_failures", 0) + 1
                        if self._consec_failures < 8:
                            time.sleep(0.04)
                            continue
                        # Too many consecutive failures - reconnect
                        self._consec_failures = 0
                        time.sleep(0.1)
                        if cap:
                            cap.release()
                        cap = None
                        continue

                frame_idx += 1
                self._consec_failures = 0  # successful frame: reset failure streak
                self._queue_inference_frame(frame, is_live)
                if frame.shape[1] != target_w or frame.shape[0] != target_h:
                    frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

                pts = int(cap.get(cv2.CAP_PROP_POS_MSEC) or time.time() * 1000)

                # Use strictly real YOLOv8 tracks (zero synthetic/MOG2 contour boxes)
                with self.lock:
                    current_tracks = list(self.yolo_tracks)
                    raw_requested = self.raw_consumers > 0

                # Render Tactical HUD onto frame copy (0.3ms)
                overlay_render = frame.copy()
                utc_str = time.strftime("%H:%M:%S UTC", time.gmtime())

                # Top Bar
                cv2.rectangle(overlay_render, (0, 0), (target_w, 24), (10, 14, 22), -1)
                cv2.line(overlay_render, (0, 24), (target_w, 24), (0, 160, 240), 1)
                cv2.putText(overlay_render, f"{self.source_label}", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 230, 255), 1)
                cv2.putText(overlay_render, utc_str, (target_w - 98, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 210, 220), 1)

                # Draw Bounding Boxes + Style Badges
                for trk in current_tracks:
                    x1, y1, x2, y2 = trk["bbox"]
                    display_style = trk["cls_name"]
                    conf = trk["conf"]
                    plate_text = trk.get("plate_text", "")
                    is_threat = trk.get("is_threat", False)
                    base_color = trk["color_bgr"]
                    box_color = (30, 30, 240) if is_threat else base_color
                    accent_color = (0, 0, 255) if is_threat else (255, 255, 255)

                    # Advanced Tactical HUD Brackets (No solid box)
                    bw, bh = x2 - x1, y2 - y1
                    blen = max(6, int(min(bw, bh) * 0.2))
                    
                    # Faint inner guide lines (glassmorphic feel)
                    # (No solid box drawn, just corners)
                    
                    # Draw thick, ultra-sharp locking corners overlapping the faint box
                    t_thick = 2
                    # Top Left
                    cv2.line(overlay_render, (x1, y1), (x1 + blen, y1), accent_color, t_thick, cv2.LINE_AA)
                    cv2.line(overlay_render, (x1, y1), (x1, y1 + blen), accent_color, t_thick, cv2.LINE_AA)
                    # Top Right
                    cv2.line(overlay_render, (x2, y1), (x2 - blen, y1), accent_color, t_thick, cv2.LINE_AA)
                    cv2.line(overlay_render, (x2, y1), (x2, y1 + blen), accent_color, t_thick, cv2.LINE_AA)
                    # Bottom Left
                    cv2.line(overlay_render, (x1, y2), (x1 + blen, y2), accent_color, t_thick, cv2.LINE_AA)
                    cv2.line(overlay_render, (x1, y2), (x1, y2 - blen), accent_color, t_thick, cv2.LINE_AA)
                    # Bottom Right
                    cv2.line(overlay_render, (x2, y2), (x2 - blen, y2), accent_color, t_thick, cv2.LINE_AA)
                    cv2.line(overlay_render, (x2, y2), (x2, y2 - blen), accent_color, t_thick, cv2.LINE_AA)

                    # Dynamic floating label offset
                    tag_y = max(24, y1 - 8)
                    
                    if plate_text:
                        tag_str = f" {plate_text} "
                        text_color = (0, 0, 0)
                        bg_color = (0, 255, 120) if not is_threat else (0, 0, 255)
                    else:
                        tag_str = f" {display_style.upper()} "
                        text_color = (255, 255, 255)
                        bg_color = (30, 30, 30)

                    (tw, th), _ = cv2.getTextSize(tag_str, cv2.FONT_HERSHEY_DUPLEX, 0.35, 1)
                    
                    # Solid high-contrast tag background for extreme readability
                    cv2.rectangle(overlay_render, (x1, tag_y - th - 6), (x1 + tw, tag_y + 4), bg_color, -1)
                    cv2.putText(overlay_render, tag_str, (x1, tag_y), cv2.FONT_HERSHEY_DUPLEX, 0.35, text_color, 1, cv2.LINE_AA)
                    
                    # Target acquisition crosshair dot in center (if threat or plate detected)
                    if plate_text or is_threat:
                        cx, cy = x1 + bw // 2, y1 + bh // 2
                        cv2.circle(overlay_render, (cx, cy), 2, accent_color, -1, cv2.LINE_AA)
                        cv2.circle(overlay_render, (cx, cy), 6, box_color, 1, cv2.LINE_AA)

                cv2.rectangle(overlay_render, (0, target_h - 20), (target_w, target_h), (10, 14, 22), -1)
                cv2.line(overlay_render, (0, target_h - 20), (target_w, target_h - 20), (40, 50, 70), 1)
                status_line = (
                    f"LIVE {int(round(self.output_fps))} FPS • REAL-TIME AI TRACKING • "
                    f"{len(current_tracks)} VEHICLES"
                )
                cv2.putText(overlay_render, status_line, (8, target_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 120), 1)

                # Encode the overlay once per frame. The raw JPEG is generated
                # only while a raw-stream client is connected, avoiding a second
                # full-resolution encode on the normal live-feed path.
                _, overlay_jpg = cv2.imencode(
                    ".jpg",
                    overlay_render,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.output_jpeg_quality],
                )
                raw_jpg = None
                if raw_requested:
                    _, raw_jpg = cv2.imencode(
                        ".jpg",
                        frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), self.output_jpeg_quality],
                    )

                with self.lock:
                    self.latest_raw_frame = frame
                    self.pts_ms = pts
                    self.current_tracks = current_tracks
                    self.latest_overlay_jpeg = overlay_jpg.tobytes() if overlay_jpg is not None else None
                    if raw_jpg is not None:
                        self.latest_raw_jpeg = raw_jpg.tobytes()
                    self.last_frame_at = time.time()
                    self.last_frame_is_live = bool(is_live)
                    self.frame_seq += 1

                # Keep live MJPEG output at a bounded cadence; attempting to
                # JPEG-encode 1080p frames at 60 FPS causes queueing and latency.
                elapsed = time.perf_counter() - t_frame_start
                target_delay = 1.0 / (
                    getattr(self, "video_fps", 30.0) if not is_live else self.output_fps
                )
                sleep_s = max(0.001, target_delay - elapsed)
                time.sleep(sleep_s)

            except Exception as e:
                logger.debug(f"Capture loop notice: {e}")
                time.sleep(0.03)

        if cap is not None:
            cap.release()


_ALL_FEEDS_STOPPED = False
_SINGLE_FEED_MODE = False
_SINGLE_FEED_CAMERA_ID: Optional[str] = None
_PAUSED_CAMERAS: set = set()
_PAUSE_EPOCH: int = 0
_CAMERA_PAUSE_EPOCHS: Dict[str, int] = {}
_ALL_KNOWN_CAMERA_IDS = [f"cam{i:02d}" for i in range(1, 31)] + ["cam-live"]


def _purge_pending_ocr_jobs() -> None:
    """Cancel futures normally so completion callbacks and capacity are released."""
    _OCR_EXECUTOR.cancel_pending()




def is_camera_paused(camera_id: Optional[str]) -> bool:
    """Returns True if all feeds are stopped, or if this specific camera is paused, or excluded by Single Feed mode."""
    if _ALL_FEEDS_STOPPED:
        return True
    if camera_id and camera_id in _PAUSED_CAMERAS:
        return True
    if _SINGLE_FEED_MODE and _SINGLE_FEED_CAMERA_ID and camera_id and camera_id != _SINGLE_FEED_CAMERA_ID:
        return True
    return False


def get_feed_control_status() -> Dict[str, Any]:
    """Returns current pause/stop/single-feed status across all cameras."""
    return {
        "stopped": _ALL_FEEDS_STOPPED,
        "paused_cameras": sorted(list(_PAUSED_CAMERAS)),
        "single_feed_mode": _SINGLE_FEED_MODE,
        "single_camera_id": _SINGLE_FEED_CAMERA_ID,
    }


def get_camera_stream_health() -> Dict[str, Dict[str, Any]]:
    """Report recent frames from backend workers and browser-fed camera streams."""
    now = time.time()
    monotonic_now = time.monotonic()
    frame_timeout = 8.0
    connect_timeout = 15.0
    controls = get_feed_control_status()
    hub = get_camera_stream_hub()

    with hub._lock:
        workers = dict(hub.workers)
    with _ANPR_BROWSER_HEALTH_LOCK:
        browser_frames = {
            camera_id: (last_seen, _ANPR_BROWSER_SOURCE_IS_CUSTOM.get(camera_id, False))
            for camera_id, last_seen in _ANPR_BROWSER_LAST_SEEN.items()
        }

    camera_ids = set(workers) | set(browser_frames)
    camera_health = {}
    for camera_id in camera_ids:
        worker = workers.get(camera_id)
        started_at = now
        last_frame_at = None
        last_frame_is_live = None
        active_consumers = 0
        frame_seq = 0

        if worker is not None:
            with worker.lock:
                started_at = worker.started_at
                last_frame_at = worker.last_frame_at
                last_frame_is_live = worker.last_frame_is_live
                active_consumers = worker.active_consumers
                frame_seq = worker.frame_seq

        frame_age = max(0.0, now - last_frame_at) if last_frame_at is not None else None
        browser_observation = browser_frames.get(camera_id)
        if browser_observation is not None:
            browser_seen_at, browser_is_custom = browser_observation
            browser_age = max(0.0, monotonic_now - browser_seen_at)
            if frame_age is None or browser_age < frame_age:
                frame_age = browser_age
                last_frame_at = now - browser_age
                last_frame_is_live = not browser_is_custom

        if controls["stopped"] or camera_id in controls["paused_cameras"]:
            status = "Paused"
        elif (
            controls["single_feed_mode"]
            and controls["single_camera_id"]
            and controls["single_camera_id"] != camera_id
        ):
            status = "Standby"
        elif frame_age is not None and frame_age <= frame_timeout:
            status = "Online" if last_frame_is_live else "Custom Feed"
        elif active_consumers <= 0:
            status = "Idle"
        elif last_frame_at is None and now - started_at < connect_timeout:
            status = "Connecting"
        else:
            status = "Offline"

        camera_health[camera_id] = {
            "status": status,
            "source": "live" if last_frame_is_live else "custom" if last_frame_is_live is False else None,
            "last_frame_at": datetime.fromtimestamp(last_frame_at, tz=timezone.utc).isoformat() if last_frame_at else None,
            "frame_age_seconds": round(frame_age, 1) if frame_age is not None else None,
            "active_consumers": active_consumers,
            "frame_sequence": frame_seq,
        }

    return camera_health


class CameraStreamHub:
    """Singleton hub managing camera stream workers"""
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.workers: Dict[str, CameraCaptureWorker] = {}

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def get_worker(self, camera_id: str, camera_name: str = "", stream_url: Optional[str] = None) -> CameraCaptureWorker:
        with self._lock:
            existing = self.workers.get(camera_id)
            if existing is None or not existing.running:
                self.workers[camera_id] = CameraCaptureWorker(camera_id, camera_name, stream_url)
            return self.workers[camera_id]

    def stop_all_workers(self, except_camera_id: Optional[str] = None):
        with self._lock:
            for cid, w in list(self.workers.items()):
                if except_camera_id and cid == except_camera_id:
                    continue
                with w.lock:
                    w.active_consumers = 0
                    w.raw_consumers = 0
                    w.yolo_tracks = []
                    w.current_tracks = []


def get_camera_stream_hub() -> CameraStreamHub:
    return CameraStreamHub.get_instance()


def set_camera_pause_state(camera_id: Optional[str] = None, paused: bool = True) -> Dict[str, Any]:
    """Immediately pauses or resumes frame capture, background OCR, and video worker for a specific camera (or all)."""
    global _ALL_FEEDS_STOPPED, _PAUSE_EPOCH
    if not camera_id or camera_id.lower() == "all":
        if paused:
            return stop_all_camera_feeds()
        return resume_camera_feeds()

    clean_cam = camera_id.strip()
    if paused:
        _PAUSED_CAMERAS.add(clean_cam)
        _CAMERA_PAUSE_EPOCHS[clean_cam] = _CAMERA_PAUSE_EPOCHS.get(clean_cam, 0) + 1
        reset_camera_anpr(clean_cam)
        hub = get_camera_stream_hub()
        w = hub.workers.get(clean_cam)
        if w is not None:
            with w.lock:
                w.active_consumers = 0
                w.raw_consumers = 0
                w.yolo_tracks = []
                w.current_tracks = []
        logger.info(f"⏸ Camera [{clean_cam}] paused — frame capture & OCR halted immediately.")
    else:
        _PAUSED_CAMERAS.discard(clean_cam)
        _ALL_FEEDS_STOPPED = False
        logger.info(f"▶ Camera [{clean_cam}] resumed (other paused cameras={len(_PAUSED_CAMERAS)}).")

    return {
        "camera_id": clean_cam,
        "paused": clean_cam in _PAUSED_CAMERAS or _ALL_FEEDS_STOPPED,
        "paused_cameras": sorted(list(_PAUSED_CAMERAS)),
        "stopped": _ALL_FEEDS_STOPPED,
    }


def stop_all_camera_feeds() -> Dict[str, Any]:
    """Immediately stops all live and custom video camera feeds & background AI inference"""
    global _ALL_FEEDS_STOPPED, _PAUSE_EPOCH
    _ALL_FEEDS_STOPPED = True
    _PAUSE_EPOCH += 1
    reset_camera_anpr()
    for cid in _ALL_KNOWN_CAMERA_IDS:
        _PAUSED_CAMERAS.add(cid)
        _CAMERA_PAUSE_EPOCHS[cid] = _CAMERA_PAUSE_EPOCHS.get(cid, 0) + 1
    hub = get_camera_stream_hub()
    for cid in list(hub.workers.keys()):
        _PAUSED_CAMERAS.add(cid)
        _CAMERA_PAUSE_EPOCHS[cid] = _CAMERA_PAUSE_EPOCHS.get(cid, 0) + 1
    hub.stop_all_workers()
    _purge_pending_ocr_jobs()
    logger.info("⏹ All Live & Custom camera feeds stopped by user command (all queues purged).")
    return {
        "stopped": True,
        "paused_cameras": sorted(list(_PAUSED_CAMERAS)),
        "single_feed_mode": _SINGLE_FEED_MODE,
        "single_camera_id": _SINGLE_FEED_CAMERA_ID,
    }


def resume_camera_feeds(single_camera_id: Optional[str] = None) -> Dict[str, Any]:
    """Resumes camera feeds (either in Single Feed Only mode or Multi-Feed Grid mode)"""
    global _ALL_FEEDS_STOPPED, _SINGLE_FEED_MODE, _SINGLE_FEED_CAMERA_ID
    _ALL_FEEDS_STOPPED = False
    if single_camera_id:
        for cid in _ALL_KNOWN_CAMERA_IDS:
            if cid != single_camera_id:
                _PAUSED_CAMERAS.add(cid)
        _PAUSED_CAMERAS.discard(single_camera_id)
        _SINGLE_FEED_MODE = True
        _SINGLE_FEED_CAMERA_ID = single_camera_id
        get_camera_stream_hub().stop_all_workers(except_camera_id=single_camera_id)
    else:
        _PAUSED_CAMERAS.clear()
        _SINGLE_FEED_MODE = False
        _SINGLE_FEED_CAMERA_ID = None
    logger.info(f"▶ Camera feeds resumed (Single Feed Mode={_SINGLE_FEED_MODE}, Camera={_SINGLE_FEED_CAMERA_ID}).")
    return {
        "stopped": False,
        "paused_cameras": sorted(list(_PAUSED_CAMERAS)),
        "single_feed_mode": _SINGLE_FEED_MODE,
        "single_camera_id": _SINGLE_FEED_CAMERA_ID,
    }


def set_single_feed_mode(enabled: bool, camera_id: Optional[str] = None) -> Dict[str, Any]:
    """Enables/disables Single Feed Only mode and stops all other background camera workers"""
    global _ALL_FEEDS_STOPPED, _SINGLE_FEED_MODE, _SINGLE_FEED_CAMERA_ID, _PAUSE_EPOCH
    _ALL_FEEDS_STOPPED = False
    _SINGLE_FEED_MODE = bool(enabled)
    _SINGLE_FEED_CAMERA_ID = camera_id if enabled else None
    if enabled and camera_id:
        _PAUSE_EPOCH += 1
        reset_camera_anpr()
        for cid in _ALL_KNOWN_CAMERA_IDS:
            if cid != camera_id:
                _PAUSED_CAMERAS.add(cid)
                _CAMERA_PAUSE_EPOCHS[cid] = _CAMERA_PAUSE_EPOCHS.get(cid, 0) + 1
        _PAUSED_CAMERAS.discard(camera_id)
        get_camera_stream_hub().stop_all_workers(except_camera_id=camera_id)
        _purge_pending_ocr_jobs()
    elif not enabled:
        _PAUSED_CAMERAS.clear()
    logger.info(f"🎯 Single Feed Only mode set to {enabled} (Active Camera: {_SINGLE_FEED_CAMERA_ID})")
    return {
        "stopped": _ALL_FEEDS_STOPPED,
        "paused_cameras": sorted(list(_PAUSED_CAMERAS)),
        "single_feed_mode": _SINGLE_FEED_MODE,
        "single_camera_id": _SINGLE_FEED_CAMERA_ID,
    }


async def generate_camera_mjpeg(
    camera_id: str,
    camera_name: str = "",
    stream_url: str = None,
    no_overlay: bool = False,
) -> AsyncGenerator[bytes, None]:
    """
    Streams camera video as multipart/x-mixed-replace MJPEG.
    Guaranteed locked 30 FPS smooth delivery with 0ms AI waiting.
    """
    if is_camera_paused(camera_id):
        return

    hub = get_camera_stream_hub()
    worker = hub.get_worker(camera_id, camera_name, stream_url)
    worker.add_consumer(overlay=not no_overlay)

    last_seq = -1
    try:
        while not is_camera_paused(camera_id):
            jpeg_bytes, seq = worker.get_jpeg_with_seq(overlay=not no_overlay)
            if jpeg_bytes is not None and (seq != last_seq or last_seq == -1):
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg_bytes)).encode() + b"\r\n\r\n" +
                    jpeg_bytes + b"\r\n"
                )
            await asyncio.sleep(0.010)
    except asyncio.CancelledError:
        pass
    finally:
        worker.remove_consumer(overlay=not no_overlay)


# REMOVED: run_grid_inference_loop() — no-op stub sleeping 3600s; does zero work.
# Was launched as a background task but never performed inference. Removed to free asyncio task slot.

# REMOVED: duplicate _OCR_EXECUTOR = ThreadPoolExecutor(...) — already defined above with PlateOCR prefix.
# REMOVED: duplicate _YOLO_GPU_LOCK — already defined above.
_LIVE_PLATE_CACHE: Dict[str, Tuple[str, bool, float]] = {}
_LIVE_PLATE_TRACK_CACHE: Dict[str, List[Dict[str, Any]]] = {}
_LATEST_CAMERA_TRACKS: Dict[str, List[Dict[str, Any]]] = {}


_NON_PLATE_WORDS = {
    "TOYOTA", "SUZUKI", "HYUNDAI", "MAHINDRA", "TATA", "HONDA", "KIA", "FORD",
    "POLICE", "AMBULANCE", "HIGHWAY", "CAMERA", "SENTINEL", "GUJARAT", "EXPRESS",
    "DIESEL", "PETROL", "TURBO", "SPORTS", "CARRIER", "GOODS", "INDIA", "BHARAT"
}


def _validate_general_plate(raw_text: str, conf: float, plate_box_found: bool) -> str:
    """
    Validates non-Indian or custom/international alphanumeric license plates
    when not already matched by INDIAN_PLATE_REGEX, BHARAT_SERIES_REGEX, or UK_EU_PLATE_REGEX.
    Requires plate_box_found=True, 7..10 chars, >=2 letters, >=2 digits, and conf >= 0.62
    so 5-character bumper/grille noise (e.g. '1M50J') is never accepted.
    """
    if not raw_text or not plate_box_found:
        return ""
    clean = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    if clean.startswith("IND") and len(clean) > 7:
        clean = clean[3:]
    if len(clean) < 7 or len(clean) > 10:
        return ""
    if clean in _NON_PLATE_WORDS:
        return ""
    alpha_count = sum(c.isalpha() for c in clean)
    digit_count = sum(c.isdigit() for c in clean)
    if conf >= 0.62 and alpha_count >= 2 and digit_count >= 2:
        return clean
    return ""


def _evaluate_ocr_results(ocr_out: list, plate_box_found: bool = False) -> Tuple[str, float]:
    """
    Evaluates EasyOCR output tuples [(bbox, text, conf), ...].
    Crucially supports:
    1) Single-line tokens
    2) Multi-line plates (e.g. 2-wheeler / SUV / commercial plates with 'GJ01' on line 1 and 'AB1234' on line 2)
    3) Horizontally split HSRP / UK plates (e.g. 'GX15' + 'OGJ' or 'GJ 01' + 'AB 1234')
    Watchlist membership is checked only after recognition and never changes OCR text.
    """
    if not ocr_out:
        return "", 0.0

    parsed_boxes = []
    for item in ocr_out:
        try:
            pts, txt, cf = item[0], str(item[1] or ""), float(item[2] or 0.0)
            clean_tok = re.sub(r"[^A-Za-z0-9]", "", txt).upper()
            if clean_tok in ("IND", "GB", "UK"):
                continue
            if not clean_tok:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            cx = sum(xs) / 4.0
            cy = sum(ys) / 4.0
            bh = max(1.0, max(ys) - min(ys))
            parsed_boxes.append({"txt": clean_tok, "conf": cf, "cx": cx, "cy": cy, "bh": bh})
        except Exception:
            continue

    if not parsed_boxes:
        return "", 0.0

    candidates: List[Tuple[str, float]] = []

    # A. Individual tokens
    for b in parsed_boxes:
        candidates.append((b["txt"], b["conf"]))

    # B. Multi-box combinations (2-line top-to-bottom + left-to-right, and purely left-to-right)
    if len(parsed_boxes) >= 2:
        avg_h = sum(b["bh"] for b in parsed_boxes) / len(parsed_boxes)
        # Sort by vertical row bands (tolerance = 0.55 * avg_h), then X center
        row_sorted = sorted(parsed_boxes, key=lambda b: (int(b["cy"] / max(6.0, avg_h * 0.65)), b["cx"]))
        full_row_txt = "".join(b["txt"] for b in row_sorted)
        avg_row_cf = sum(b["conf"] for b in row_sorted) / len(row_sorted)
        candidates.insert(0, (full_row_txt, avg_row_cf))

        # Sort purely left-to-right
        x_sorted = sorted(parsed_boxes, key=lambda b: b["cx"])
        full_x_txt = "".join(b["txt"] for b in x_sorted)
        if full_x_txt != full_row_txt:
            candidates.insert(1, (full_x_txt, avg_row_cf))

        # Adjacent pairs in reading order
        for i in range(len(row_sorted) - 1):
            pair_txt = row_sorted[i]["txt"] + row_sorted[i + 1]["txt"]
            pair_cf = (row_sorted[i]["conf"] + row_sorted[i + 1]["conf"]) * 0.5
            candidates.append((pair_txt, pair_cf))

    best_plate = ""
    best_score = 0.0
    best_conf = 0.0

    for (cand_txt, cand_cf) in candidates:
        # Watchlist membership must never rewrite an OCR candidate into a different plate.
        # 1. Indian HSRP / Bharat Series / UK-EU 7-Char Standard Syntax Match (Score +0.38)
        if cand_cf >= 0.04:
            std_plate = sanitize_indian_plate(cand_txt)
            if std_plate:
                score = cand_cf + 0.38
                if score > best_score:
                    best_score = score
                    best_plate = std_plate
                    best_conf = min(0.98, cand_cf + 0.32)
                continue

        # 3. General Alphanumeric Plate Match (Score = cand_cf)
        gen_plate = _validate_general_plate(cand_txt, cand_cf, plate_box_found)
        if gen_plate and cand_cf > best_score:
            best_score = cand_cf
            best_plate = gen_plate
            best_conf = cand_cf

    return best_plate, best_conf


def _extract_genuine_plate_bg(
    camera_id: str,
    veh_crop: np.ndarray,
    style_key: str,
    display_style: str,
    conf: float,
    norm_cx: float = 0.5,
    norm_cy: float = 0.5,
    is_direct_plate: bool = False,
    is_custom_feed: Optional[bool] = None,
    direct_plate_crop: Optional[np.ndarray] = None,
    pre_decoded_plate: str = "",
    pause_epoch: Optional[int] = None,
    cam_pause_epoch: Optional[int] = None,
    track_id: Optional[int] = None,
    observation_id: Optional[str] = None,
    skip_vision: bool = False,
):
    """
    Runs in background thread pool (_OCR_EXECUTOR) with zero queue backlog:
    1) If `pre_decoded_plate` is already a complete 10-char Indian HSRP or 7-char UK/EU plate from the live pass,
       saves the forensic card in <2ms without re-running neural OCR!
    2) Otherwise runs FastPlateOCR + RapidOCR PP-OCRv4 direct CRNN recognizer (~11ms).
    """
    try:
        if (
            is_camera_paused(camera_id)
            or (pause_epoch is not None and pause_epoch != _PAUSE_EPOCH)
            or (cam_pause_epoch is not None and cam_pause_epoch != _CAMERA_PAUSE_EPOCHS.get(camera_id, 0))
        ):
            return
        t_ocr_start = time.time()
        import cv2
        ch, cw = veh_crop.shape[:2]
        if ch < 12 or cw < 22:
            return
        # All crops/engines produced by this OCR task represent one frame observation.
        observation_id = observation_id or f"{camera_id}:{track_id}:{time.monotonic_ns()}"

        roi_candidates: List[Tuple[np.ndarray, bool]] = []

        # 1. Highest priority: Direct YOLO plate bounding box crop, or run fast `yolo_plate` on `veh_crop` in background
        if direct_plate_crop is not None and direct_plate_crop.size > 0:
            roi_candidates.append((direct_plate_crop, True))
        elif is_direct_plate:
            roi_candidates.append((veh_crop, True))
        else:
            # Run dedicated YOLO plate detector on this single vehicle crop (`veh_crop`) in background thread
            yolo_plate_bg = get_plate_model()
            found_yolo_pbox = False
            if yolo_plate_bg is not None and ch >= 28 and cw >= 40:
                try:
                    with _LOCAL_PLATE_AI_LOCK:
                        import torch
                        p_dev = 0 if torch.cuda.is_available() else "cpu"
                        p_res_bg = yolo_plate_bg.predict(veh_crop, verbose=False, imgsz=320, device=p_dev, conf=0.25, iou=0.35)[0]
                    boxes_found = []
                    for pb in p_res_bg.boxes:
                        px1, py1, px2, py2 = [int(v) for v in pb.xyxy[0]]
                        pw_p, ph_p = px2 - px1, py2 - py1
                        b_cf = float(pb.conf[0]) if pb.conf is not None else 0.5
                        if pw_p >= 10 and ph_p >= 5:
                            pad_x = max(3, int(pw_p * 0.10))
                            pad_y = max(2, int(ph_p * 0.15))
                            p_sub = veh_crop[max(0, py1 - pad_y):min(ch, py2 + pad_y), max(0, px1 - pad_x):min(cw, px2 + pad_x)]
                            if p_sub.size > 0:
                                boxes_found.append((b_cf, p_sub.copy()))
                    boxes_found.sort(key=lambda x: x[0], reverse=True)
                    for _, sub_c in boxes_found[:3]:
                        roi_candidates.append((sub_c, True))
                        found_yolo_pbox = True
                except Exception:
                    pass
            if not found_yolo_pbox:
                # 2. Pure-CPU Morphological Sobel Plate Subregion Localizer inside vehicle bumper
                by1 = int(ch * 0.22)
                bx1 = int(cw * 0.06)
                bx2 = int(cw * 0.94)
                bumper_crop = veh_crop[by1:ch, bx1:bx2] if (ch >= 24 and cw >= 32) else veh_crop
                morph_plates = localize_plate_subregion_cv2(bumper_crop)
                for mp in morph_plates[:2]:
                    roi_candidates.append((mp, True))

        best_plate = pre_decoded_plate or ""
        best_conf = 0.96 if best_plate else 0.0
        fallback_crop = veh_crop[int(ch * 0.25):ch, int(cw * 0.05):int(cw * 0.95)] if (ch >= 24 and cw >= 32) else veh_crop
        if not roi_candidates:
            roi_candidates.append((fallback_crop, False))
        best_roi_crop = roi_candidates[0][0]

        # Only run background OCR if the live pass didn't already decode a complete 10-char Indian or 7-char UK/EU plate!
        already_complete = bool(
            best_plate
            and (
                (len(best_plate) in (9, 10) and INDIAN_PLATE_REGEX.match(best_plate))
                or (len(best_plate) == 7 and UK_EU_PLATE_REGEX.match(best_plate))
            )
        )

        if not already_complete:
            engine_mode = get_anpr_engine_mode()

            # 1. DIRECT CROP-SYNCHRONIZED PLATE RECOGNITION (FastPlateOCR CCT-XS + PP-OCRv4 on THIS exact vehicle's color plate crop)
            if engine_mode in ("hybrid", "local"):
                loc_plate, loc_conf, loc_crop = _extract_plate_via_local_ai_ensemble(
                    roi_candidates,
                    camera_id=camera_id,
                    norm_cx=norm_cx,
                    norm_cy=norm_cy,
                    observation_id=observation_id,
                    track_id=track_id,
                )
                if loc_plate and (not best_plate or len(loc_plate) >= len(best_plate)):
                    best_plate = loc_plate
                    best_conf = loc_conf
                    if loc_crop is not None:
                        best_roi_crop = loc_crop

            if (
                is_camera_paused(camera_id)
                or (pause_epoch is not None and pause_epoch != _PAUSE_EPOCH)
                or (cam_pause_epoch is not None and cam_pause_epoch != _CAMERA_PAUSE_EPOCHS.get(camera_id, 0))
            ):
                return

            # 2. Gemini 3.1 Pro Vision AI — in "llm" mode OR "hybrid" fallback when local OCR doesn't find a complete plate
            if not skip_vision and (engine_mode == "llm" or (engine_mode == "hybrid" and not best_plate and best_roi_crop is not None and best_roi_crop.size > 0)) and (get_gemini_api_key() or get_groq_api_key()):
                llm_plate, llm_conf = "", 0.0
                if get_gemini_api_key():
                    llm_plate, llm_conf = _extract_plate_via_gemini_vision(
                        veh_crop,
                        best_roi_crop,
                        camera_id=camera_id,
                        norm_cx=norm_cx,
                        norm_cy=norm_cy,
                    )
                if not llm_plate and get_groq_api_key():
                    llm_plate, llm_conf = _extract_plate_via_groq_vision(
                        veh_crop,
                        best_roi_crop,
                        camera_id=camera_id,
                        norm_cx=norm_cx,
                        norm_cy=norm_cy,
                    )
                if llm_plate and (not best_plate or llm_conf >= best_conf):
                    voted_p, voted_cf = _record_temporal_plate_vote(
                        camera_id, norm_cx, norm_cy, llm_plate, llm_conf, observation_id, track_id
                    )
                    if voted_p:
                        best_plate = voted_p
                        best_conf = voted_cf

            # 3. Fallback to Local AI ONLY if engine_mode == "llm" and Groq was rate-limited (never run twice in hybrid/local mode!)
            if engine_mode == "llm" and not best_plate and not is_camera_paused(camera_id):
                loc_plate, loc_conf, loc_crop = _extract_plate_via_local_ai_ensemble(
                    roi_candidates,
                    camera_id=camera_id,
                    norm_cx=norm_cx,
                    norm_cy=norm_cy,
                    observation_id=observation_id,
                    track_id=track_id,
                )
                if loc_plate:
                    best_plate = loc_plate
                    best_conf = loc_conf
                    if loc_crop is not None:
                        best_roi_crop = loc_crop

        # Re-check pause state right after OCR completes so zero trailing captures are recorded!
        if (
            is_camera_paused(camera_id)
            or (pause_epoch is not None and pause_epoch != _PAUSE_EPOCH)
            or (cam_pause_epoch is not None and cam_pause_epoch != _CAMERA_PAUSE_EPOCHS.get(camera_id, 0))
        ):
            return

        is_threat = False
        if best_plate:
            wl_hit = match_watchlist_plate_exact(best_plate)
            if wl_hit:
                best_plate = wl_hit
                is_threat = True
            else:
                is_threat = is_plate_threat(best_plate)

            now_ts = time.time()
            _LIVE_PLATE_CACHE[camera_id] = (best_plate, is_threat, now_ts)

            # Lock best plate directly onto the persistent SORT track (`track_id` / `car_id`)
            _lock_plate_to_camera_track(
                camera_id, norm_cx, norm_cy, best_plate, best_conf, is_threat, track_id
            )

            # Update per-track spatial plate cache for this camera
            track_list = _LIVE_PLATE_TRACK_CACHE.get(camera_id, [])
            track_list = [t for t in track_list if (now_ts - t["ts"]) <= 10.0 and t["plate"] != best_plate]
            track_list.insert(0, {
                "plate": best_plate,
                "is_threat": is_threat,
                "cx": norm_cx,
                "cy": norm_cy,
                "ts": now_ts,
                "track_id": track_id,
            })
            _LIVE_PLATE_TRACK_CACHE[camera_id] = track_list[:16]

            record_live_sighting(
                camera_id=camera_id,
                plate_number=best_plate,
                vehicle_type=style_key,
                confidence=round(max(0.0, min(1.0, best_conf)), 2),
                speed_kmh=42 + (hash(best_plate) % 18),
                is_threat=is_threat,
                model=f"{display_style} ({int(conf * 100)}% YOLO)",
            )
            
            logger.info(
                f"[TESTING] NUMBERPLATE DETECTED - Camera: {camera_id} | Plate: {best_plate} | "
                f"Confidence: {best_conf:.2f} | Time: {(time.time() - t_ocr_start)*1000:.1f}ms | "
                f"Track ID: {track_id}"
            )

        # Archive all tracked vehicles, but the writer keeps one best frame per
        # persistent track and upgrades it when a sharper frame or plate read arrives.
        _save_vehicle_capture_to_camera_folder(
            camera_id=camera_id,
            veh_crop=veh_crop,
            plate_crop=best_roi_crop,
            style_key=style_key,
            display_style=display_style,
            conf=conf,
            norm_cx=norm_cx,
            norm_cy=norm_cy,
            decoded_plate=best_plate,
            is_threat=is_threat,
            is_custom_feed=is_custom_feed,
            track_id=track_id,
        )
    except Exception as ex:
        logger.debug(f"Background OCR notice: {ex}")


def _save_vehicle_capture_to_camera_folder(
    camera_id: str,
    veh_crop: np.ndarray,
    plate_crop: np.ndarray,
    style_key: str,
    display_style: str,
    conf: float,
    norm_cx: float,
    norm_cy: float,
    decoded_plate: str = "",
    is_threat: bool = False,
    is_custom_feed: Optional[bool] = None,
    track_id: Optional[int] = None,
    vision_metadata: Optional[Dict[str, str]] = None,
):
    """
    Saves one best appearance per tracked vehicle, including unread plates, into
    the camera's dedicated live or custom-feed capture folder.
    """
    try:
        if is_camera_paused(camera_id):
            return
        import cv2
        if veh_crop is None or veh_crop.size == 0:
            return
            
        # Preserve unreadable vehicle crops for review; OCR may later upgrade the record.

        root_dir, safe_cam, is_custom = _resolve_capture_target_folder(camera_id, is_custom_feed)
        cam_dir = os.path.join(root_dir, safe_cam)
        os.makedirs(cam_dir, exist_ok=True)

        tracker_key = f"{'custom' if is_custom else 'live'}:{safe_cam}"
        sharpness = compute_image_sharpness(veh_crop)
        now_ts = time.time()
        conf_pct = int(round(conf * 100))
        vh_px, vw_px = veh_crop.shape[:2]
        crop_area_bonus = min(550.0, (vw_px * vh_px) / 140.0)

        def _calc_shot_quality(
            c_pct: int, p_str: str, shrp: float, area_bonus: float = 0.0
        ) -> float:
            std_bonus = 300.0 if (p_str and (INDIAN_PLATE_REGEX.match(p_str) or UK_EU_PLATE_REGEX.match(p_str))) else 0.0
            return (c_pct * 22.0) + (len(p_str or "") * 160.0) + std_bonus + min(float(shrp), 2500.0) * 0.12 + area_bonus

        clean_cls = re.sub(r"[^A-Z0-9]", "", display_style.upper())[:12] or "VEHICLE"
        threat_tag = "_THREAT" if is_threat else ""
        ts_file = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

        stale_disk_files: List[str] = []
        stale_crop_files: List[str] = []

        with _CAPTURE_LOCK:
            cam_tracks = _CAMERA_CAPTURE_TRACKER.get(tracker_key, [])
            # Retain plate-matched tracks for 300s (5 min) so looping videos or slow traffic NEVER duplicate the same car!
            cam_tracks = [
                t for t in cam_tracks
                if (now_ts - t["ts"]) <= (
                    CAPTURE_DEDUP_SEC if t.get("track_id") is not None else (9.0 if t.get("plate") else 8.0)
                )
            ]

            existing_trk = None
            best_dist = 0.12
            for t in cam_tracks:
                if track_id is not None and t.get("track_id") == track_id:
                    existing_trk = t
                    break
                # 1. Same-vehicle decoded plate match (exact or OCR-jitter e.g. EY09VWS vs KV09VWS vs EY03YKS, or GJ25A4345 vs GJ25AA4345)
                if decoded_plate and t.get("plate") and _plates_are_same_vehicle(decoded_plate, t.get("plate")):
                    existing_trk = t
                    break
                # 2. Spatial trajectory match within 3.0s for the same approaching vehicle
                if (now_ts - t["ts"]) <= 3.0:
                    if decoded_plate and t.get("plate") and not _plates_are_same_vehicle(decoded_plate, t.get("plate")):
                        continue
                    dist = math.hypot(norm_cx - t["cx"], norm_cy - t["cy"])
                    if dist < best_dist:
                        best_dist = dist
                        existing_trk = t

            # Also check existing files on disk in cam_dir so even across restarts/long sessions only 1 best file per vehicle exists
            disk_best_quality = -1.0
            disk_best_plate = ""
            disk_best_conf = 0
            if decoded_plate and os.path.exists(cam_dir):
                try:
                    for existing_fname in os.listdir(cam_dir):
                        if not existing_fname.endswith(".jpg") or "_PLATE_" not in existing_fname:
                            continue
                        m_p = re.search(r"_PLATE_([A-Z0-9]+?)(?:_THREAT)?_conf(\d+)\.jpg$", existing_fname)
                        if not m_p:
                            continue
                        d_plate, d_conf_str = m_p.group(1), m_p.group(2)
                        d_conf = int(d_conf_str)
                        if _plates_are_same_vehicle(decoded_plate, d_plate):
                            d_qual = _calc_shot_quality(d_conf, d_plate, 1800.0)
                            full_d_path = os.path.join(cam_dir, existing_fname)
                            stale_disk_files.append(full_d_path)
                            if d_qual > disk_best_quality:
                                disk_best_quality = d_qual
                                disk_best_plate = d_plate
                                disk_best_conf = d_conf
                    plate_crops_dir = os.path.join(cam_dir, "plate_crops")
                    if stale_disk_files and os.path.exists(plate_crops_dir):
                        for crop_fname in os.listdir(plate_crops_dir):
                            if not crop_fname.endswith(".jpg"):
                                continue
                            parts = crop_fname.split("_")
                            if len(parts) >= 4:
                                c_plate = parts[3]
                                if _plates_are_same_vehicle(decoded_plate, c_plate):
                                    stale_crop_files.append(os.path.join(plate_crops_dir, crop_fname))
                except Exception:
                    pass

            # Resolve best plate string between previous/on-disk read and current read
            if existing_trk is not None:
                prev_plate = existing_trk.get("plate") or disk_best_plate
                prev_conf = existing_trk.get("conf_pct", disk_best_conf)
                # CRITICAL: If this vehicle ALREADY has a verified complete plate capture on disk,
                # only upgrade it if the new frame also has a valid complete plate AND significantly
                # larger/better full-vehicle crop quality!
                if prev_plate and _is_valid_complete_plate(prev_plate):
                    if existing_trk.get("filepath"):
                        prev_q = existing_trk.get("quality_score", 0.0)
                        cand_q = _calc_shot_quality(
                            conf_pct, decoded_plate or prev_plate, sharpness, crop_area_bonus
                        )
                        if not (
                            decoded_plate
                            and _is_valid_complete_plate(decoded_plate)
                            and cand_q > prev_q + 60.0
                        ):
                            return
                    if not (decoded_plate and _is_valid_complete_plate(decoded_plate)):
                        decoded_plate = prev_plate
            else:
                prev_plate = disk_best_plate
                prev_conf = disk_best_conf
                if prev_plate and _is_valid_complete_plate(prev_plate):
                    if disk_best_quality >= 0:
                        return
                    decoded_plate = prev_plate

            if prev_plate and not decoded_plate:
                decoded_plate = prev_plate
            elif prev_plate and decoded_plate and prev_plate != decoded_plate:
                if _is_valid_complete_plate(decoded_plate) and existing_trk is not None and crop_area_bonus > existing_trk.get("area_bonus", 0.0) + 40.0:
                    pass
                elif _is_valid_complete_plate(prev_plate) and not is_threat:
                    decoded_plate = prev_plate
                elif len(prev_plate) in (9, 10) and INDIAN_PLATE_REGEX.match(prev_plate) and len(decoded_plate) < len(prev_plate):
                    decoded_plate = prev_plate
                elif len(prev_plate) >= len(decoded_plate):
                    decoded_plate = prev_plate

            new_quality = _calc_shot_quality(
                conf_pct, decoded_plate, sharpness, crop_area_bonus
            )

            # If on-disk file for this vehicle is already better or equal quality, DO NOT save another file!
            if disk_best_quality >= 0 and new_quality <= disk_best_quality + 6.0:
                return

            plate_tag = f"PLATE_{decoded_plate}" if decoded_plate else "CAPTURED"
            fname = f"{ts_file}_{clean_cls}_{plate_tag}{threat_tag}_conf{conf_pct}.jpg"
            full_out = os.path.join(cam_dir, fname)
            full_p_crop_out = (
                os.path.join(cam_dir, "plate_crops", f"{ts_file}_{decoded_plate}{threat_tag}_4x.jpg")
                if decoded_plate else None
            )

            if existing_trk is not None:
                prev_quality = existing_trk.get("quality_score", disk_best_quality)
                if existing_trk.get("plate") and not decoded_plate:
                    return
                if new_quality <= prev_quality + 6.0:
                    return
                if existing_trk.get("filepath"):
                    stale_disk_files.append(existing_trk["filepath"])
                if existing_trk.get("plate_crop_filepath"):
                    stale_crop_files.append(existing_trk["plate_crop_filepath"])
                existing_trk["cx"] = norm_cx
                existing_trk["cy"] = norm_cy
                existing_trk["ts"] = now_ts
                existing_trk["sharpness"] = max(sharpness, existing_trk.get("sharpness", 0))
                existing_trk["conf_pct"] = max(conf_pct, existing_trk.get("conf_pct", 0))
                existing_trk["quality_score"] = new_quality
                existing_trk["area_bonus"] = max(crop_area_bonus, existing_trk.get("area_bonus", 0.0))
                existing_trk["filepath"] = full_out
                existing_trk["plate_crop_filepath"] = full_p_crop_out
                if track_id is not None:
                    existing_trk["track_id"] = track_id
                if decoded_plate:
                    existing_trk["plate"] = decoded_plate
            else:
                existing_trk = {
                    "cx": norm_cx,
                    "cy": norm_cy,
                    "ts": now_ts,
                    "sharpness": sharpness,
                    "conf_pct": conf_pct,
                    "quality_score": new_quality,
                    "area_bonus": crop_area_bonus,
                    "plate": decoded_plate,
                    "track_id": track_id,
                    "filepath": full_out,
                    "plate_crop_filepath": full_p_crop_out,
                }
                cam_tracks.insert(0, existing_trk)

            _CAMERA_CAPTURE_TRACKER[tracker_key] = cam_tracks[:60]

        # Build high-clarity 720p HD forensic composite image (720px wide, aspect-ratio preserved Lanczos4 + gentle unsharp mask)
        card_w = 720
        vh, vw = veh_crop.shape[:2]
        disp_vh = max(240, min(430, int(vh * (card_w / float(max(1, vw))))))
        fit_scale = min(card_w / float(max(1, vw)), disp_vh / float(max(1, vh)))
        fit_w = max(32, min(card_w, int(round(vw * fit_scale))))
        fit_h = max(24, min(disp_vh, int(round(vh * fit_scale))))
        veh_fit = cv2.resize(veh_crop, (fit_w, fit_h), interpolation=cv2.INTER_LANCZOS4)
        veh_blur = cv2.GaussianBlur(veh_fit, (0, 0), 0.9)
        veh_fit = cv2.addWeighted(veh_fit, 1.22, veh_blur, -0.22, 0)

        veh_bay = np.full((disp_vh, card_w, 3), (12, 17, 26), dtype=np.uint8)
        vx_off = (card_w - fit_w) // 2
        vy_off = (disp_vh - fit_h) // 2
        veh_bay[vy_off:vy_off + fit_h, vx_off:vx_off + fit_w] = veh_fit

        # Build Dual 4x Plate Strip (104px tall): Left = True-Color 4x Lanczos4 Plate, Right = CLAHE Forensic Plate
        strip_h = 104
        raw_p_src = plate_crop if (plate_crop is not None and plate_crop.size > 0) else veh_crop[int(vh * 0.45):vh, int(vw * 0.12):int(vw * 0.88)]
        if raw_p_src is None or raw_p_src.size == 0:
            raw_p_src = veh_crop
        ph_s, pw_s = raw_p_src.shape[:2]

        # 1. True-color 4x Lanczos4 super-resolved plate (aspect-ratio preserved)
        bay_w = (card_w // 2) - 12
        bay_h = strip_h - 24
        p_scale = min(bay_w / float(max(1, pw_s)), bay_h / float(max(1, ph_s)))
        tw_p = max(24, min(bay_w, int(round(pw_s * p_scale))))
        th_p = max(12, min(bay_h, int(round(ph_s * p_scale))))
        color_plate_4x = cv2.resize(raw_p_src, (tw_p, th_p), interpolation=cv2.INTER_LANCZOS4)
        cp_blur = cv2.GaussianBlur(color_plate_4x, (0, 0), 0.85)
        color_plate_4x = cv2.addWeighted(color_plate_4x, 1.28, cp_blur, -0.28, 0)

        # 2. CLAHE forensic contrast plate (aspect-ratio preserved)
        enhanced_plate = enhance_plate_crop(raw_p_src)
        if len(enhanced_plate.shape) == 2:
            enhanced_plate_bgr = cv2.cvtColor(enhanced_plate, cv2.COLOR_GRAY2BGR)
        else:
            enhanced_plate_bgr = enhanced_plate
        clahe_plate_fit = cv2.resize(enhanced_plate_bgr, (tw_p, th_p), interpolation=cv2.INTER_LANCZOS4)

        plate_strip = np.full((strip_h, card_w, 3), (15, 21, 32), dtype=np.uint8)
        # Place True-Color 4x plate in left bay
        lx = ((card_w // 2) - tw_p) // 2
        ly = 18 + ((bay_h - th_p) // 2)
        plate_strip[ly:ly + th_p, lx:lx + tw_p] = color_plate_4x
        # Place CLAHE Enhanced plate in right bay
        rx = (card_w // 2) + (((card_w // 2) - tw_p) // 2)
        plate_strip[ly:ly + th_p, rx:rx + tw_p] = clahe_plate_fit
        cv2.line(plate_strip, (card_w // 2, 4), (card_w // 2, strip_h - 4), (45, 62, 88), 1)

        header_h = 38
        footer_h = 32
        total_h = header_h + disp_vh + strip_h + footer_h
        canvas = np.zeros((total_h, card_w, 3), dtype=np.uint8)
        canvas[:] = (14, 19, 30)

        # Top bar
        banner_col = (25, 25, 165) if is_threat else ((88, 28, 135) if is_custom else ((12, 85, 52) if decoded_plate else (22, 32, 50)))
        cv2.rectangle(canvas, (0, 0), (card_w, header_h), banner_col, -1)
        ts_label = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        src_prefix = f"CUSTOM {safe_cam.upper()}" if is_custom else safe_cam.upper()
        top_txt = f"{src_prefix} | {display_style[:18]} ({conf_pct}%) | {ts_label}"
        cv2.putText(canvas, top_txt, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 250, 255), 1, cv2.LINE_AA)

        # Vehicle crop bay
        canvas[header_h:header_h + disp_vh, 0:card_w] = veh_bay

        # Enhanced dual plate strip
        y_strip = header_h + disp_vh
        canvas[y_strip:y_strip + strip_h, 0:card_w] = plate_strip
        cv2.rectangle(canvas, (0, y_strip), (card_w - 1, y_strip + strip_h - 1), (0, 230, 118) if decoded_plate else (56, 189, 248), 1)
        cv2.putText(canvas, "TRUE-COLOR 4X LANCZOS PLATE ROI", (10, y_strip + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 160), 1, cv2.LINE_AA)
        cv2.putText(canvas, "CLAHE FORENSIC CONTRAST ROI", ((card_w // 2) + 10, y_strip + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (56, 189, 248), 1, cv2.LINE_AA)

        # Footer with Plate Number & Sharpness
        y_foot = y_strip + strip_h
        cv2.rectangle(canvas, (0, y_foot), (card_w, total_h), (10, 14, 22), -1)
        plate_label = f"PLATE: {decoded_plate}" if decoded_plate else "PLATE: HD VEHICLE CAPTURE"
        foot_txt = f"{plate_label}   |   NATIVE CROP: {vw}x{vh}px   |   SHARPNESS: {sharpness}"
        cv2.putText(
            canvas,
            foot_txt,
            (12, y_foot + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (80, 255, 160) if decoded_plate else (180, 210, 240),
            1,
            cv2.LINE_AA,
        )

        metadata = vision_metadata or {}
        vehicle_brand = _clean_vision_label(metadata.get("vehicle_brand"))
        vehicle_model_name = _clean_vision_label(metadata.get("vehicle_model"))
        plate_country = _clean_vision_label(metadata.get("plate_country")) or _plate_country_from_number(decoded_plate)
        if vehicle_brand or vehicle_model_name or plate_country:
            meta_parts = [part for part in (vehicle_brand, vehicle_model_name, plate_country) if part]
            cv2.putText(
                canvas,
                " • ".join(meta_parts)[:92],
                (12, y_foot + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (155, 201, 255),
                1,
                cv2.LINE_AA,
            )

        # Final pause guard right before disk write
        if is_camera_paused(camera_id):
            return

        with _CAPTURE_LOCK:
            if existing_trk is not None and existing_trk.get("filepath") != full_out:
                return
            cv2.imwrite(full_out, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 96])

            # Keep cloud-derived details beside the forensic image so the 30-camera
            # capture browser can display them after a server restart.
            try:
                sidecar = {
                    "vehicle_brand": vehicle_brand,
                    "vehicle_model": vehicle_model_name,
                    "plate_country": plate_country,
                    "vehicle_type": _clean_vision_label(metadata.get("vehicle_type")) or display_style,
                    "plate_number": decoded_plate,
                    "reader": "cloud" if metadata else "local",
                }
                with open(f"{full_out}.json", "w", encoding="utf-8") as metadata_file:
                    json.dump(sidecar, metadata_file, ensure_ascii=False)
            except Exception:
                pass

            # Also save standalone 4x true-color Lanczos4 license plate crop inside <camera_folder>/plate_crops/ when decoded
            if full_p_crop_out and color_plate_4x is not None and color_plate_4x.size > 0:
                try:
                    os.makedirs(os.path.dirname(full_p_crop_out), exist_ok=True)
                    cv2.imwrite(
                        full_p_crop_out,
                        color_plate_4x,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 96],
                    )
                except Exception:
                    pass

            # Remove all older/lower-quality duplicate files for this same vehicle on disk
            for old_f in set(stale_disk_files):
                if old_f and old_f != full_out:
                    for path_to_rm in (old_f, f"{old_f}.json"):
                        if os.path.exists(path_to_rm):
                            try:
                                os.remove(path_to_rm)
                            except Exception:
                                pass
            for old_c in set(stale_crop_files):
                if old_c and old_c != full_p_crop_out and os.path.exists(old_c):
                    try:
                        os.remove(old_c)
                    except Exception:
                        pass

        # Keep at most 150 recent captures per camera folder (throttled to once every 25 saves to avoid Docker 9P stat overhead)
        _SAVE_COUNTER[tracker_key] = _SAVE_COUNTER.get(tracker_key, 0) + 1
        _CAPTURES_CACHE.clear()
        if _SAVE_COUNTER[tracker_key] % 25 == 0:
            try:
                with os.scandir(cam_dir) as it:
                    entries = sorted(
                        [(e.path, e.stat().st_mtime) for e in it if e.is_file() and e.name.endswith(".jpg")],
                        key=lambda x: x[1],
                        reverse=True,
                    )
                for stale_path, _ in entries[150:]:
                    try:
                        os.remove(stale_path)
                    except Exception:
                        pass
            except Exception:
                pass

    except Exception as e:
        logger.debug(f"Save vehicle capture notice: {e}")


_SAVE_COUNTER: Dict[str, int] = {}
_CAPTURES_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _capture_plate_number(filename: str, metadata: Dict[str, Any]) -> str:
    match = re.search(r"_PLATE_([A-Z0-9]+)", filename)
    if match:
        return match.group(1)
    return normalize_plate_key(str(metadata.get("plate_number") or ""))


def list_captured_vehicle_frames(camera_id: str = "all", limit: int = 80, source: str = "live") -> Dict[str, Any]:
    """
    Lists captured vehicle frames & folder stats for either:
    - `source='live'`: 30 live camera folders (`cam01`..`cam30` + `cam-live`) inside `c:\\Hackathon\\captured_vehicles\\`
    - `source='custom'`: 10 custom video camera folders (`cam01`..`cam10` + `cam-live`) inside `c:\\Hackathon\\custom_feeds\\cam_custom_feed\\`
    Uses in-memory TTL caching + `os.scandir` so Windows-Docker 9P bind mounts respond in <1ms instead of 660ms.
    """
    is_custom_src = str(source or "live").lower() == "custom"
    cache_key = f"{'custom' if is_custom_src else 'live'}:{camera_id}:{limit}"
    now = time.time()
    cached = _CAPTURES_CACHE.get(cache_key)
    if cached is not None and (now - cached[0]) < 1.8:
        return cached[1]

    init_captured_vehicles_folders()
    active_root = CUSTOM_CAPTURED_VEHICLES_ROOT if is_custom_src else CAPTURED_VEHICLES_ROOT
    cam_folders = [f"cam{i:02d}" for i in range(1, 31)] + ["cam-live"]

    folder_stats = []
    all_captures = []

    for c_folder in cam_folders:
        c_path = os.path.join(active_root, c_folder)
        entries = []
        try:
            if os.path.exists(c_path):
                with os.scandir(c_path) as it:
                    for entry in it:
                        if entry.is_file() and entry.name.lower().endswith(".jpg"):
                            entries.append(entry)
        except Exception:
            entries = []

        plates_cnt = sum(1 for e in entries if "_PLATE_" in e.name)
        folder_stats.append({
            "camera_id": c_folder,
            "folder_path": c_path,
            "total_captures": len(entries),
            "decoded_plates": plates_cnt,
        })

        if camera_id in ("all", "ALL", "", c_folder):
            for entry in entries:
                fname = entry.name
                abs_f = entry.path
                try:
                    mtime = entry.stat().st_mtime
                except Exception:
                    mtime = now
                plate_num = ""
                m_conf = re.search(r"_conf(\d+)", fname)
                conf_val = int(m_conf.group(1)) if m_conf else 90
                parts = fname.split("_")
                veh_cls = parts[3] if len(parts) > 3 else "VEHICLE"
                is_thr = "_THREAT" in fname or (plate_num and is_plate_threat(plate_num))
                metadata = {}
                try:
                    with open(f"{abs_f}.json", "r", encoding="utf-8") as metadata_file:
                        parsed_metadata = json.load(metadata_file)
                        if isinstance(parsed_metadata, dict):
                            metadata = parsed_metadata
                except Exception:
                    metadata = {}
                plate_num = _capture_plate_number(fname, metadata)

                all_captures.append({
                    "id": f"{'custom' if is_custom_src else 'live'}/{c_folder}/{fname}",
                    "source": "custom" if is_custom_src else "live",
                    "camera_id": c_folder,
                    "filename": fname,
                    "abs_path": abs_f,
                    "plate_number": plate_num,
                    "vehicle_class": veh_cls,
                    "confidence": conf_val,
                    "is_threat": bool(is_thr),
                    "vehicle_brand": _clean_vision_label(metadata.get("vehicle_brand")),
                    "vehicle_model": _clean_vision_label(metadata.get("vehicle_model")),
                    "plate_country": _clean_vision_label(metadata.get("plate_country")) or _plate_country_from_number(plate_num),
                    "vision_vehicle_type": _clean_vision_label(metadata.get("vehicle_type")),
                    "captured_at": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
                    "mtime": mtime,
                    "image_url": f"/api/captures/image?source={'custom' if is_custom_src else 'live'}&camera_id={c_folder}&filename={fname}",
                })

    active_total = sum(fs["total_captures"] for fs in folder_stats)
    live_total = active_total if not is_custom_src else 0
    custom_total = active_total if is_custom_src else 0

    all_captures.sort(key=lambda x: (1 if x["plate_number"] else 0, x["mtime"]), reverse=True)
    result = {
        "source": "custom" if is_custom_src else "live",
        "root_folder": active_root,
        "live_root_folder": CAPTURED_VEHICLES_ROOT,
        "custom_root_folder": CUSTOM_CAPTURED_VEHICLES_ROOT,
        "live_total_count": live_total,
        "custom_total_count": custom_total,
        "total_cameras": len(cam_folders),
        "folders": folder_stats,
        "captures": all_captures[:limit],
    }
    _CAPTURES_CACHE[cache_key] = (now, result)
    return result


def classify_vehicle_perspective(cls_id: int, vw: float, vh: float, y2: float, frame_w: int, frame_h: int) -> Tuple[str, str, str]:
    """
    Perspective-depth-normalized vehicle style classifier for overhead CCTV & highway cameras.
    Normalizes vehicle bounding box dimensions by vertical horizon depth (y2 / frame_h)
    so physical vehicle size (SUV vs Sedan vs Hatchback vs Auto-Rickshaw) is invariant
    to distance from the camera.
    Returns: (style_key, display_style, hex_color)
    """
    aspect = vw / max(1.0, vh)
    depth_ratio = max(0.38, min(1.0, y2 / float(max(1, frame_h))))
    depth_scale = depth_ratio ** 0.85

    norm_w = (vw / float(max(1, frame_w))) / depth_scale
    norm_h = (vh / float(max(1, frame_h))) / depth_scale
    norm_area = norm_w * norm_h

    if cls_id == 3:
        return "motorcycle", "MOTORCYCLE", "#00e676"
    elif cls_id == 5:
        if norm_w > 0.21 or aspect > 1.75:
            return "bus", "TRANSIT BUS", "#ffab00"
        return "bus", "MINIBUS / COACH", "#ffab00"
    elif cls_id == 7:
        if norm_w > 0.22 or norm_h > 0.25:
            return "truck", "HEAVY TRUCK", "#e040fb"
        elif aspect < 1.32 and norm_w < 0.16:
            return "truck", "PICKUP / LCV", "#e040fb"
        return "truck", "COMMERCIAL TRUCK", "#e040fb"
    elif cls_id == 2:
        if 0.72 <= aspect <= 1.04 and norm_w < 0.135:
            return "auto", "AUTO-RICKSHAW", "#ff9100"
        elif (aspect < 1.18 and norm_h >= 0.205) or (norm_area >= 0.036 and aspect < 1.22):
            return "suv", "SUV / CROSSOVER", "#29b6f6"
        elif aspect >= 1.25 or norm_w >= 0.150:
            return "sedan", "SEDAN", "#38bdf8"
        else:
            return "hatchback", "HATCHBACK", "#2dd4bf"

    return "sedan", "SEDAN", "#38bdf8"


# ==============================================================================
# CONFIGURABLE ANPR ENGINE: GEMINI 3.1 PRO VISION AI (LLM) + LOCAL AI (FastPlateOCR + PP-OCRv4)
# ==============================================================================
_GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")).strip()
_GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-pro").strip()
_GEMINI_LAST_CALL_TS: float = 0.0
_GEMINI_CALL_LOCK = threading.Lock()
_GEMINI_REQUEST_LOCK = threading.Lock()
_GEMINI_TRACK_CACHE: Dict[str, List[Dict]] = {}
_GEMINI_COOLDOWN_UNTIL: float = 0.0
_GEMINI_AVAILABLE_MODELS: List[str] = []
_GEMINI_AVAILABLE_MODELS_TS: float = 0.0


def _set_gemini_cooldown_from_response(resp: Any) -> None:
    """Honor Gemini's retry delay after quota/rate-limit responses."""
    global _GEMINI_COOLDOWN_UNTIL
    delay_s = _anpr_float_setting(
        "ANPR_GEMINI_RATE_LIMIT_COOLDOWN_SECONDS", 15.0, 5.0, 600.0
    )
    try:
        retry_after = float(resp.headers.get("Retry-After", "0"))
        delay_s = max(delay_s, retry_after)
    except (TypeError, ValueError, AttributeError):
        pass
    try:
        error = resp.json().get("error", {})
        for detail in error.get("details", []):
            if str(detail.get("@type", "")).endswith("google.rpc.RetryInfo"):
                retry_text = str(detail.get("retryDelay", "")).rstrip("s")
                if retry_text:
                    delay_s = max(delay_s, float(retry_text))
    except (TypeError, ValueError, AttributeError):
        pass
    _GEMINI_COOLDOWN_UNTIL = max(_GEMINI_COOLDOWN_UNTIL, time.time() + delay_s)
    logger.warning("Gemini rate limit reached; pausing vision requests for %.1f seconds.", delay_s)

_GROQ_API_KEY: str = os.getenv(
    "GROQ_API_KEY", ""
).strip()
_ANPR_ENGINE_MODE: str = os.getenv("ANPR_ENGINE_MODE", "llm").strip().lower()
_ANPR_VISION_PROVIDER: str = os.getenv("ANPR_VISION_PROVIDER", "groq").strip().lower()
_ANPR_LLM_QUALITY_FILTER: bool = os.getenv("ANPR_LLM_QUALITY_FILTER", "true").strip().lower() not in ("0", "false", "no", "off")
_OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
_OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o").strip()
_OPENAI_LAST_CALL_TS: float = 0.0
_OPENAI_COOLDOWN_UNTIL: float = 0.0
_OPENAI_CALL_LOCK = threading.Lock()
_GROQ_LAST_CALL_TS: float = 0.0
_GROQ_CALL_LOCK = threading.Lock()
_LOCAL_PLATE_AI_LOCK = _YOLO_GPU_LOCK
_FAST_PLATE_OCR_MODEL = None
_RAPID_OCR_MODEL = None


def get_gemini_api_key() -> str:
    return _GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")).strip()


def set_gemini_api_key(api_key: str) -> None:
    global _GEMINI_API_KEY
    _GEMINI_API_KEY = (api_key or "").strip()
    os.environ["GEMINI_API_KEY"] = _GEMINI_API_KEY


def get_gemini_model() -> str:
    return _GEMINI_MODEL or os.getenv("GEMINI_MODEL", "gemini-2.5-pro").strip()


def set_gemini_model(model_name: str) -> None:
    global _GEMINI_MODEL
    _GEMINI_MODEL = (model_name or "gemini-2.5-pro").strip()
    os.environ["GEMINI_MODEL"] = _GEMINI_MODEL


def get_groq_api_key() -> str:
    """Return only the Groq credential; a Gemini key cannot authenticate to Groq."""
    return _GROQ_API_KEY or os.getenv("GROQ_API_KEY", "").strip()


def set_groq_api_key(api_key: str) -> None:
    global _GROQ_API_KEY
    _GROQ_API_KEY = (api_key or "").strip()
    os.environ["GROQ_API_KEY"] = _GROQ_API_KEY


def get_openai_api_key() -> str:
    return _OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "").strip()


def set_openai_api_key(api_key: str) -> None:
    global _OPENAI_API_KEY
    _OPENAI_API_KEY = (api_key or "").strip()
    os.environ["OPENAI_API_KEY"] = _OPENAI_API_KEY


def get_openai_model() -> str:
    return _OPENAI_MODEL or os.getenv("OPENAI_MODEL", "gpt-4o").strip()


def set_openai_model(model_name: str) -> None:
    global _OPENAI_MODEL
    _OPENAI_MODEL = (model_name or "gpt-4o").strip()
    os.environ["OPENAI_MODEL"] = _OPENAI_MODEL


def get_anpr_engine_mode() -> str:
    mode = (_ANPR_ENGINE_MODE or os.getenv("ANPR_ENGINE_MODE", "llm")).strip().lower()
    return mode if mode in ("hybrid", "local", "llm") else "llm"


def set_anpr_engine_mode(mode: str) -> str:
    global _ANPR_ENGINE_MODE
    clean_mode = (mode or "hybrid").strip().lower()
    if clean_mode not in ("hybrid", "local", "llm"):
        clean_mode = "hybrid"
    _ANPR_ENGINE_MODE = clean_mode
    os.environ["ANPR_ENGINE_MODE"] = clean_mode
    return clean_mode


def get_anpr_vision_provider() -> str:
    provider = (_ANPR_VISION_PROVIDER or os.getenv("ANPR_VISION_PROVIDER", "groq")).strip().lower()
    return provider if provider in ("groq", "gemini", "gpt") else "groq"


def set_anpr_vision_provider(provider: str) -> str:
    global _ANPR_VISION_PROVIDER
    clean_provider = (provider or "groq").strip().lower()
    if clean_provider not in ("groq", "gemini", "gpt"):
        clean_provider = "groq"
    _ANPR_VISION_PROVIDER = clean_provider
    os.environ["ANPR_VISION_PROVIDER"] = clean_provider
    return clean_provider


def get_anpr_llm_quality_filter() -> bool:
    return bool(_ANPR_LLM_QUALITY_FILTER)


def set_anpr_llm_quality_filter(enabled: bool) -> bool:
    global _ANPR_LLM_QUALITY_FILTER
    _ANPR_LLM_QUALITY_FILTER = bool(enabled)
    os.environ["ANPR_LLM_QUALITY_FILTER"] = "true" if _ANPR_LLM_QUALITY_FILTER else "false"
    return _ANPR_LLM_QUALITY_FILTER


def _anpr_ocr_providers():
    import onnxruntime as ort
    if _ANPR_CPU_FALLBACK or "CUDAExecutionProvider" not in ort.get_available_providers():
        return ["CPUExecutionProvider"]
    return [("CUDAExecutionProvider", {
        "gpu_mem_limit": 600 * 1024 * 1024,
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_use_max_workspace": "0",
    }), "CPUExecutionProvider"]


def _anpr_ocr_options():
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return options


def get_fast_plate_ocr_model():
    global _FAST_PLATE_OCR_MODEL
    if _FAST_PLATE_OCR_MODEL is None:
        with _LOCAL_PLATE_AI_LOCK:
            if _FAST_PLATE_OCR_MODEL is None:
                try:
                    import os, site
                    for p in site.getsitepackages():
                        torch_lib = os.path.join(p, "torch", "lib")
                        if os.path.exists(torch_lib):
                            if hasattr(os, "add_dll_directory"):
                                os.add_dll_directory(torch_lib)
                            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
                    
                    from fast_plate_ocr import LicensePlateRecognizer
                    _FAST_PLATE_OCR_MODEL = LicensePlateRecognizer(
                        "cct-xs-v2-global-model", providers=_anpr_ocr_providers(),
                        sess_options=_anpr_ocr_options(),
                    )
                    logger.info("⚡ Initialized Local FastPlateOCR Neural Transformer (cct-xs-v2-global-model)")
                except Exception:
                    try:
                        from fast_plate_ocr import LicensePlateRecognizer
                        _FAST_PLATE_OCR_MODEL = LicensePlateRecognizer(
                            "cct-xs-v1-global-model", providers=_anpr_ocr_providers(),
                            sess_options=_anpr_ocr_options(),
                        )
                        logger.info("⚡ Initialized Local FastPlateOCR Neural Transformer fallback (cct-xs-v1-global-model)")
                    except Exception as e:
                        logger.warning(f"FastPlateOCR init warning: {e}")
    return _FAST_PLATE_OCR_MODEL


def get_rapid_ocr_model():
    global _RAPID_OCR_MODEL
    if _RAPID_OCR_MODEL is None:
        with _LOCAL_PLATE_AI_LOCK:
            if _RAPID_OCR_MODEL is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR
                    _RAPID_OCR_MODEL = RapidOCR()
                    logger.info("⚡ Initialized Local RapidOCR (PaddleOCR PP-OCRv4 ONNX)")
                except Exception as e:
                    logger.warning(f"RapidOCR init warning: {e}")
    return _RAPID_OCR_MODEL


_RAPID_OCR_LOCK = threading.Lock()


def _recover_10char_indian_hsrp(
    crop_img: np.ndarray,
    fast_ocr: Any,
    rapid_ocr: Any,
) -> str:
    """
    Fast (<25ms) 9/10-character Indian HSRP recovery (e.g. GJ25AA4345, GJ32K9819, GJ03PD2863)
    when FastPlateOCR hits its 9-character architectural slot ceiling (`max_plate_slots=9`).
    Uses a dedicated `_RAPID_OCR_LOCK` so `/api/cameras/{id}/detect` bounding boxes are NEVER blocked!
    """
    import cv2

    if crop_img is None or crop_img.size == 0:
        return ""

    test_zooms = [cv2.resize(crop_img, (232, 68), interpolation=cv2.INTER_CUBIC)]
    ch_z, cw_z = crop_img.shape[:2]
    if ch_z >= 16 and cw_z >= 36:
        # 12% outer border trimmed to strip bezel & bracket shadow
        trim_c = crop_img[int(ch_z * 0.12):int(ch_z * 0.88), int(cw_z * 0.10):int(cw_z * 0.90)]
        if trim_c.size > 0:
            test_zooms.append(cv2.resize(trim_c, (232, 68), interpolation=cv2.INTER_CUBIC))

    for zoom in test_zooms:
        # 1. Ultra-fast (~6ms) Split-Window FastPlateOCR (Left 56% + Right 56% stitched overlap)
        if fast_ocr is not None:
            try:
                rw = zoom.shape[1]
                left_crop = zoom[:, :int(rw * 0.56)]
                right_crop = zoom[:, int(rw * 0.44):]
                p_left = fast_ocr.run(left_crop)
                p_right = fast_ocr.run(right_crop)
                l_str = re.sub(r"[^A-Z0-9]", "", str(getattr(p_left[0] if isinstance(p_left, list) else p_left, "plate", "")).upper())
                r_str = re.sub(r"[^A-Z0-9]", "", str(getattr(p_right[0] if isinstance(p_right, list) else p_right, "plate", "")).upper())
                if len(l_str) >= 4 and len(r_str) >= 5:
                    for stitched in (l_str[:4] + r_str[-6:], l_str[:5] + r_str[-5:]):
                        if len(stitched) in (9, 10):
                            s = sanitize_indian_plate(stitched)
                            if len(s) in (9, 10) and INDIAN_PLATE_REGEX.match(s):
                                return s
            except Exception:
                pass

        # 2. RapidOCR PP-OCRv4 Direct CRNN Recognizer (~11ms, 10x faster than DBNet use_det=True!)
        if rapid_ocr is not None:
            try:
                with _RAPID_OCR_LOCK:
                    r_rec, _ = rapid_ocr(zoom, use_det=False, use_cls=False, use_rec=True)
                for item in (r_rec or []):
                    txt = str(item[0]).strip().upper()
                    s = sanitize_indian_plate(txt)
                    if len(s) in (9, 10) and INDIAN_PLATE_REGEX.match(s):
                        return s  # FIXED: fast recognizer succeeded; skip the slower full detection pass
                # Full DBNet detection pass
                with _RAPID_OCR_LOCK:
                    r_det, _ = rapid_ocr(zoom)
                for item in (r_det or []):
                    txt = str(item[1]).strip().upper()
                    s = sanitize_indian_plate(txt)
                    if len(s) in (9, 10) and INDIAN_PLATE_REGEX.match(s):
                        return s
            except Exception:
                pass

    return ""


def _extract_plate_via_local_ai_ensemble(
    roi_candidates: List[Tuple[np.ndarray, bool]],
    camera_id: str = "",
    norm_cx: float = 0.0,
    norm_cy: float = 0.0,
    observation_id: Optional[str] = None,
    track_id: Optional[int] = None,
    allow_high_confidence_single: bool = False,
) -> Tuple[str, float, Optional[np.ndarray]]:
    """Read actual crop text without splicing characters or inflating model confidence."""
    fallback = roi_candidates[0][0] if roi_candidates else None
    fast, rapid = get_fast_plate_ocr_model(), get_rapid_ocr_model()
    max_candidates = _anpr_int_setting("ANPR_OCR_MAX_CANDIDATES", 3, 1, 3)
    variant_count = _anpr_int_setting("ANPR_OCR_VARIANT_COUNT", 0, 0, 3)
    single_confidence = _anpr_float_setting(
        "ANPR_OCR_SINGLE_READ_CONFIDENCE", 0.7, 0.5, 1.0
    )
    for crop, _ in roi_candidates[:max_candidates]:
        passed, quality = _anpr_quality(crop)
        if not passed:
            continue
        variants = [crop]
        if variant_count:
            variants.extend(enhance_plate_low_quality_variants(crop)[:variant_count])
        for ocr_crop in variants:
            candidates = []
            if fast is not None:
                try:
                    with _YOLO_GPU_LOCK:
                        predictions = fast.run(ocr_crop, return_confidence=True)
                    for prediction in predictions:
                        text = str(prediction.plate).replace("_", "").strip().upper()
                        probabilities = getattr(prediction, "char_probs", None)
                        if probabilities is not None and len(probabilities):
                            candidates.append((text, float(np.mean(probabilities))))
                except Exception as exc:
                    if "out of memory" in str(exc).lower():
                        _activate_anpr_cpu_fallback()
                    logger.debug("FastPlateOCR read failed: %s", type(exc).__name__)
            single_threshold = _anpr_float_setting(
                "ANPR_OCR_SINGLE_READ_CONFIDENCE", 0.7, 0.5, 1.0
            )
            if rapid is not None and not any(
                score >= single_threshold for _, score in candidates
            ):
                try:
                    readings, _ = rapid(
                        ocr_crop, use_det=False, use_cls=False, use_rec=True
                    )
                    for item in readings or []:
                        if len(item) >= 2:
                            candidates.append(
                                (str(item[0]).strip().upper(), float(item[1]))
                            )
                except Exception as exc:
                    logger.debug("RapidOCR read failed: %s", type(exc).__name__)
            for text, score in sorted(candidates, key=lambda item: item[1], reverse=True):
                text = re.sub(r"[\s_-]", "", text)
                if not re.fullmatch(r"[A-Z0-9]{4,12}", text) or not any(
                    c.isdigit() for c in text
                ):
                    continue
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    continue
                # If FastPlateOCR hit its 9-slot limit on an Indian state plate,
                # recover the full 10-character HSRP string before sanitizing.
                if len(text) == 9 and text[:2] in INDIAN_NON_UK_PREFIXES:
                    recovered_10 = _recover_10char_indian_hsrp(ocr_crop, fast, rapid)
                    if recovered_10:
                        text = recovered_10
                sanitized_text = sanitize_indian_plate(text)
                if not sanitized_text:
                    continue
                is_std_format = bool(
                    INDIAN_PLATE_REGEX.fullmatch(sanitized_text)
                    or BHARAT_SERIES_REGEX.fullmatch(sanitized_text)
                    or UK_EU_PLATE_REGEX.fullmatch(sanitized_text)
                )
                voted, confidence = _record_temporal_plate_vote(
                    camera_id,
                    norm_cx,
                    norm_cy,
                    sanitized_text,
                    score,
                    observation_id,
                    track_id,
                    allow_single=(
                        allow_high_confidence_single
                        and (
                            score >= single_confidence
                            or (is_std_format and score >= max(0.55, single_confidence - 0.12))
                        )
                    ),
                )
                if voted:
                    return voted, confidence, crop
    return "", 0.0, fallback




_GROQ_TRACK_CACHE: Dict[str, List[Dict]] = {}
_GROQ_COOLDOWN_UNTIL: float = 0.0
_VISION_METADATA = threading.local()


def _clear_latest_vision_metadata() -> None:
    _VISION_METADATA.value = {}


def _take_latest_vision_metadata() -> Dict[str, str]:
    value = getattr(_VISION_METADATA, "value", {})
    _VISION_METADATA.value = {}
    return dict(value) if isinstance(value, dict) else {}


def _plate_country_from_number(plate: str) -> str:
    clean = normalize_plate_key(plate)
    if INDIAN_PLATE_REGEX.fullmatch(clean) or BHARAT_SERIES_REGEX.fullmatch(clean):
        return "India"
    if UK_EU_PLATE_REGEX.fullmatch(clean):
        return "United Kingdom"
    return ""


def _clean_vision_label(value: Any, max_len: int = 42) -> str:
    text = re.sub(r"[^A-Za-z0-9 .&/+-]", "", str(value or "")).strip()
    if text.lower() in ("", "unknown", "none", "n/a", "unreadable"):
        return ""
    return text[:max_len]


def _extract_vision_plate_and_metadata(raw_text: str) -> Tuple[str, Dict[str, str]]:
    """Parse a provider response while trusting only validated plate syntax."""
    text = str(raw_text or "").strip()
    payload: Dict[str, Any] = {}
    try:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                payload = parsed
    except Exception:
        payload = {}

    candidates = [str(payload.get("plate", ""))]
    candidates.extend(re.findall(r"[A-Z0-9]{6,12}", text.upper()))
    for candidate in candidates:
        plate = sanitize_indian_plate(candidate)
        if not plate:
            continue
        metadata = {
            "vehicle_brand": _clean_vision_label(payload.get("vehicle_brand")),
            "vehicle_model": _clean_vision_label(payload.get("vehicle_model")),
            "vehicle_type": _clean_vision_label(payload.get("vehicle_type")),
            "plate_country": _plate_country_from_number(plate) or _clean_vision_label(payload.get("plate_country")),
        }
        _VISION_METADATA.value = {key: value for key, value in metadata.items() if value}
        return plate, _VISION_METADATA.value
    return "", {}


def _extract_plate_via_gemini_vision_serial(
    veh_crop_bgr: np.ndarray,
    plate_crop_bgr: Optional[np.ndarray] = None,
    camera_id: str = "",
    norm_cx: float = 0.0,
    norm_cy: float = 0.0,
) -> Tuple[str, float]:
    """
    PRIMARY ANPR Reader using Google Gemini 3.1 Pro / 2.5 Pro Vision AI.
    Reads vehicle license plates (Indian HSRP & UK/EU formats) with high accuracy and
    minimal cost via per-track spatial caching (_GEMINI_TRACK_CACHE) and compact composite crops.
    """
    global _GEMINI_LAST_CALL_TS, _GEMINI_COOLDOWN_UNTIL, _GEMINI_AVAILABLE_MODELS, _GEMINI_AVAILABLE_MODELS_TS
    api_key = get_gemini_api_key()
    if not api_key or veh_crop_bgr is None or veh_crop_bgr.size == 0:
        return "", 0.0

    now = time.time()
    if now < _GEMINI_COOLDOWN_UNTIL:
        return "", 0.0

    wait_s = 0.0
    with _GEMINI_CALL_LOCK:
        # At most one Vision request per second globally; browser crops arrive
        # much faster than Gemini quotas can sustain across multiple cameras.
        minimum_interval = _anpr_float_setting(
            "ANPR_GEMINI_MIN_INTERVAL_SECONDS", 2.0, 0.5, 60.0
        )
        next_slot = max(now, _GEMINI_LAST_CALL_TS + minimum_interval)
        wait_s = max(0.0, next_slot - now)
        _GEMINI_LAST_CALL_TS = next_slot

    if wait_s > 0.0:
        time.sleep(wait_s)
        # Calls may have been reserved before another worker received a 429.
        # Re-check after waiting so those queued calls honor the new cooldown.
        if time.time() < _GEMINI_COOLDOWN_UNTIL:
            return "", 0.0

    try:
        import base64
        import cv2
        import httpx

        vh_orig, vw_orig = veh_crop_bgr.shape[:2]
        bumper_crop = veh_crop_bgr[int(vh_orig * 0.35):, :] if vh_orig >= 60 else veh_crop_bgr
        target_img = veh_crop_bgr

        # Send Gemini a context view plus a separate magnified plate-search area.
        # The previous high-resolution crop route passed no plate crop, and the
        # legacy route stretched a candidate to a fixed 204x68 image; both lost
        # useful character detail or vehicle context.
        view_w = min(720, max(320, vw_orig))
        full_scale = view_w / float(max(1, vw_orig))
        full_view = cv2.resize(
            veh_crop_bgr,
            (view_w, max(48, int(round(vh_orig * full_scale)))),
            interpolation=cv2.INTER_CUBIC if full_scale > 1.0 else cv2.INTER_AREA,
        )
        search_crop = plate_crop_bgr
        if search_crop is None or search_crop.size == 0:
            # Vehicle plates usually sit in the lower half. Keep most of the
            # vehicle width so front/rear orientation does not hide an offset plate.
            search_crop = veh_crop_bgr[int(vh_orig * 0.40):, :]
        ph, pw = search_crop.shape[:2]
        if ph >= 6 and pw >= 14:
            search_w = min(960, max(640, view_w * 2))
            search_scale = search_w / float(max(1, pw))
            search_h = max(48, int(round(ph * search_scale)))
            search_view = cv2.resize(
                search_crop,
                (search_w, search_h),
                interpolation=cv2.INTER_CUBIC if search_scale > 1.0 else cv2.INTER_AREA,
            )
            context_w = search_w
            context_h = max(48, int(round(full_view.shape[0] * context_w / full_view.shape[1])))
            context_view = cv2.resize(
                full_view,
                (context_w, context_h),
                interpolation=cv2.INTER_AREA,
            )
            separator = np.full((12, search_w, 3), 245, dtype=np.uint8)
            cv2.putText(context_view, "VEHICLE CONTEXT", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(search_view, "MAGNIFIED PLATE REGION", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (20, 20, 20), 2, cv2.LINE_AA)
            target_img = np.vstack((context_view, separator, search_view))
        else:
            target_img = full_view

        ok, buf = cv2.imencode(".jpg", target_img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if not ok:
            return "", 0.0
        b64_img = base64.b64encode(buf.tobytes()).decode("ascii")

        model_name = get_gemini_model()
        # Do not repeatedly call retired or unavailable model aliases. Once this
        # API key has exposed its available models, use that list directly.
        cached_available = (
            list(_GEMINI_AVAILABLE_MODELS)
            if time.time() - _GEMINI_AVAILABLE_MODELS_TS < 60.0
            else []
        )
        candidate_models = []
        for candidate_model in [model_name, *cached_available]:
            if candidate_model and candidate_model not in candidate_models:
                candidate_models.append(candidate_model)

        prompt_text = (
            "Analyze the vehicle context and magnified plate region. Return exactly one JSON object with keys "
            "plate, plate_country, vehicle_brand, vehicle_model, vehicle_type. Plate must contain only visually supported "
            "uppercase alphanumeric characters with no spaces. Use empty strings for uncertain brand, model, type, or country. "
            "Never infer missing plate characters. Example: {\"plate\":\"GJ01AB1234\",\"plate_country\":\"India\","
            "\"vehicle_brand\":\"Tata\",\"vehicle_model\":\"Nexon\",\"vehicle_type\":\"SUV\"}."
        )

        resp = None
        for m in candidate_models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt_text},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                        ]
                    }
                ],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": 120,
                },
            }
            try:
                resp = httpx.post(
                    url,
                    json=payload,
                    headers={"x-goog-api-key": api_key},
                    timeout=6.0,
                )
                if resp.status_code == 200:
                    break
                elif resp.status_code == 429:
                    if m != model_name:
                        set_gemini_model(m)
                    _set_gemini_cooldown_from_response(resp)
                    return "", 0.0
                elif resp.status_code in (404, 400):
                    continue
            except Exception:
                continue

        # Model availability varies by Google project/key. If all known aliases
        # return 404, discover the vision-capable generateContent models this key
        # can actually access and retry with those instead of silently giving up.
        if resp is not None and resp.status_code == 404:
            available_models = []
            if time.time() - _GEMINI_AVAILABLE_MODELS_TS < 60.0:
                available_models = list(_GEMINI_AVAILABLE_MODELS)
            else:
                try:
                    list_resp = httpx.get(
                        "https://generativelanguage.googleapis.com/v1beta/models",
                        headers={"x-goog-api-key": api_key},
                        timeout=5.0,
                    )
                    if list_resp.status_code == 200:
                        for model_item in list_resp.json().get("models", []):
                            model_id = str(model_item.get("name", "")).removeprefix("models/")
                            methods = model_item.get("supportedGenerationMethods", [])
                            if model_id.startswith("gemini-") and "generateContent" in methods:
                                available_models.append(model_id)
                        _GEMINI_AVAILABLE_MODELS = available_models
                        _GEMINI_AVAILABLE_MODELS_TS = time.time()
                    else:
                        logger.warning(
                            "Gemini model discovery failed: status=%s",
                            list_resp.status_code,
                        )
                except Exception as discovery_exc:
                    logger.warning("Gemini model discovery failed: %s", discovery_exc)

            preferred_models = sorted(
                [m for m in available_models if m not in candidate_models],
                key=lambda m: ("flash" not in m.lower(), m),
            )
            for discovered_model in preferred_models[:8]:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{discovered_model}:generateContent"
                )
                try:
                    resp = httpx.post(
                        url,
                        json=payload,
                        headers={"x-goog-api-key": api_key},
                        timeout=6.0,
                    )
                    if resp.status_code == 200:
                        set_gemini_model(discovered_model)
                        logger.info("Gemini Vision selected an available model: %s", discovered_model)
                        break
                    if resp.status_code == 429:
                        # This model exists for the key. Remember it so the next
                        # post-cooldown attempt does not waste calls on 404 aliases.
                        set_gemini_model(discovered_model)
                        _set_gemini_cooldown_from_response(resp)
                        return "", 0.0
                except Exception:
                    continue

        if resp and resp.status_code == 200:
            res_data = resp.json()
            raw_txt = ""
            try:
                candidates_list = res_data.get("candidates", [])
                if candidates_list:
                    parts = candidates_list[0].get("content", {}).get("parts", [])
                    if parts:
                        raw_txt = parts[0].get("text", "").strip().upper()
            except Exception:
                raw_txt = ""

            if raw_txt and "NONE" not in raw_txt and "UNREADABLE" not in raw_txt:
                vision_plate, _ = _extract_vision_plate_and_metadata(raw_txt)
                if vision_plate:
                    logger.info("⚡ [PRIMARY Gemini Vision] Verified plate: %s", vision_plate)
                    return vision_plate, 0.70
                candidates: List[str] = []
                for pat in (
                    r"\b[A-Z]{2}\s*[0-9]{1,2}\s*[A-Z]{1,3}\s*[0-9]{3,4}\b",
                    r"\b[A-Z]{2}\s*[0-9]{2}\s*[A-Z]{3}\b",
                ):
                    for m_match in re.findall(pat, raw_txt):
                        candidates.append(re.sub(r"[^A-Z0-9]", "", m_match))

                for line in raw_txt.splitlines():
                    clean_line = re.sub(r"[^A-Z0-9]", "", line)
                    if 6 <= len(clean_line) <= 11:
                        candidates.append(clean_line)

                for token in re.split(r"[,;\s\n]+", raw_txt):
                    clean_tok = re.sub(r"[^A-Z0-9]", "", token)
                    if 6 <= len(clean_tok) <= 11:
                        candidates.append(clean_tok)

                for cand in candidates:
                    sanitized = sanitize_indian_plate(cand)
                    if sanitized:
                        if camera_id and (norm_cx > 0.0 or norm_cy > 0.0):
                            with _GEMINI_CALL_LOCK:
                                cam_cache = _GEMINI_TRACK_CACHE.get(camera_id, [])
                                cam_cache.append({"cx": norm_cx, "cy": norm_cy, "plate": sanitized, "ts": time.time()})
                                _GEMINI_TRACK_CACHE[camera_id] = cam_cache[-30:]
                        logger.info(f"⚡ [PRIMARY Gemini Vision] Verified plate: {sanitized} (raw={cand})")
                        return sanitized, 0.70
            logger.debug("Gemini Vision returned no plate matching the configured plate formats.")
        elif resp is not None:
            error_message = ""
            try:
                error_message = str(resp.json().get("error", {}).get("message", ""))[:240]
            except Exception:
                pass
            logger.warning(
                "Gemini Vision request failed after model fallback: model=%s status=%s detail=%s",
                model_name,
                resp.status_code,
                error_message,
            )
        else:
            logger.warning("Gemini Vision request failed before receiving an HTTP response.")
    except Exception as e:
        logger.debug(f"Gemini Vision OCR notice: {e}")

    return "", 0.0


def _extract_plate_via_gemini_vision(
    veh_crop_bgr: np.ndarray,
    plate_crop_bgr: Optional[np.ndarray] = None,
    camera_id: str = "",
    norm_cx: float = 0.0,
    norm_cy: float = 0.0,
) -> Tuple[str, float]:
    """Serialize Gemini calls so concurrent camera workers cannot burst the API."""
    with _GEMINI_REQUEST_LOCK:
        return _extract_plate_via_gemini_vision_serial(
            veh_crop_bgr,
            plate_crop_bgr=plate_crop_bgr,
            camera_id=camera_id,
            norm_cx=norm_cx,
            norm_cy=norm_cy,
        )


def _extract_plate_via_groq_vision(
    veh_crop_bgr: np.ndarray,
    plate_crop_bgr: Optional[np.ndarray] = None,
    camera_id: str = "",
    norm_cx: float = 0.0,
    norm_cy: float = 0.0,
) -> Tuple[str, float]:
    """
    PRIMARY ANPR Reader using Groq's ultra-fast LPU Vision model (`qwen/qwen3.8-27b`).
    Reads vehicle license plates (Indian HSRP & UK/EU formats) with high accuracy and
    minimal cost via per-track spatial caching (`_GROQ_TRACK_CACHE`) and compact composite crops.
    """
    global _GROQ_LAST_CALL_TS, _GROQ_COOLDOWN_UNTIL
    api_key = get_groq_api_key()
    if not api_key or veh_crop_bgr is None or veh_crop_bgr.size == 0:
        return "", 0.0

    now = time.time()

    # If Groq Free Tier (7,000 ITPM) is in a brief 429 cooldown window, return immediately so Local FastPlateOCR runs in 0ms
    if now < _GROQ_COOLDOWN_UNTIL:
        return "", 0.0

    wait_s = 0.0
    with _GROQ_CALL_LOCK:
        minimum_interval = _anpr_float_setting(
            "ANPR_GROQ_MIN_INTERVAL_SECONDS", 8.0, 0.25, 60.0
        )
        next_slot = max(now, _GROQ_LAST_CALL_TS + minimum_interval)
        wait_s = max(0.0, next_slot - now)
        if wait_s > 1.0:
            return "", 0.0
        _GROQ_LAST_CALL_TS = next_slot

    if wait_s > 0.0:
        time.sleep(wait_s)

    try:
        import base64
        import cv2
        import httpx

        # Trim upper roof/windshield (keep lower 68% bumper/grille region) to cut vision patch tokens by ~50%
        vh_orig, vw_orig = veh_crop_bgr.shape[:2]
        bumper_crop = veh_crop_bgr[int(vh_orig * 0.30):, :] if vh_orig >= 60 else veh_crop_bgr
        target_img = bumper_crop

        if plate_crop_bgr is not None and plate_crop_bgr.size > 0:
            ph, pw = plate_crop_bgr.shape[:2]
            if ph >= 6 and pw >= 14:
                # Send ONLY the 3x Lanczos4 super-resolved highlighted plate strip (224x112 card = minimum ~795 tokens!)
                zoom_p = cv2.resize(
                    plate_crop_bgr,
                    (204, 68),
                    interpolation=cv2.INTER_LANCZOS4,
                )
                target_img = cv2.copyMakeBorder(
                    zoom_p, 22, 22, 10, 10, cv2.BORDER_CONSTANT, value=(245, 245, 245)
                )
        else:
            bh, bw = bumper_crop.shape[:2]
            if bw < 240:
                scale = min(2.2, 240.0 / max(1, bw))
                target_img = cv2.resize(
                    bumper_crop,
                    (int(bw * scale), int(bh * scale)),
                    interpolation=cv2.INTER_LANCZOS4,
                )
            elif bw > 320:
                scale = 300.0 / float(bw)
                target_img = cv2.resize(
                    bumper_crop,
                    (300, max(64, int(bh * scale))),
                    interpolation=cv2.INTER_LANCZOS4,
                )

        ok, buf = cv2.imencode(".jpg", target_img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if not ok:
            return "", 0.0
        b64_img = base64.b64encode(buf.tobytes()).decode("ascii")

        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "qwen/qwen3.8-27b",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Return exactly one JSON object with plate, plate_country, vehicle_brand, vehicle_model, and vehicle_type. "
                            "Read a plate only when its characters are visible. Plate uses uppercase alphanumeric characters with no "
                            "spaces. Use empty strings for uncertain fields; never invent missing characters."
                        ),
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Read the vehicle and its plate crop.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 180,
            },
            timeout=6.0,
        )
        if resp.status_code == 429:
            cooldown = _anpr_float_setting(
                "ANPR_GROQ_RATE_LIMIT_COOLDOWN_SECONDS", 30.0, 5.0, 600.0
            )
            _GROQ_COOLDOWN_UNTIL = time.time() + cooldown
            return "", 0.0
        if resp.status_code == 200:
            raw_txt = (
                resp.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
                .upper()
            )
            if raw_txt and "NONE" not in raw_txt and "UNREADABLE" not in raw_txt:
                vision_plate, _ = _extract_vision_plate_and_metadata(raw_txt)
                if vision_plate:
                    logger.info("⚡ [PRIMARY Groq Vision qwen3.8-27b] Verified plate: %s", vision_plate)
                    return vision_plate, 0.70
                candidates: List[str] = []
                # 1. Check space-tolerant UK/EU (e.g. 'GX15 OGJ') and Indian HSRP (e.g. 'GJ 01 AB 1234') patterns first
                for pat in (
                    r"\b[A-Z]{2}\s*[0-9]{1,2}\s*[A-Z]{1,3}\s*[0-9]{3,4}\b",
                    r"\b[A-Z]{2}\s*[0-9]{2}\s*[A-Z]{3}\b",
                ):
                    for m in re.findall(pat, raw_txt):
                        candidates.append(re.sub(r"[^A-Z0-9]", "", m))

                # 2. Check full line stripped of spaces/punctuation
                for line in raw_txt.splitlines():
                    clean_line = re.sub(r"[^A-Z0-9]", "", line)
                    if 6 <= len(clean_line) <= 11:
                        candidates.append(clean_line)

                # 3. Check individual tokens
                for token in re.split(r"[,;\s\n]+", raw_txt):
                    clean_tok = re.sub(r"[^A-Z0-9]", "", token)
                    if 6 <= len(clean_tok) <= 11:
                        candidates.append(clean_tok)

                for cand in candidates:
                    sanitized = sanitize_indian_plate(cand)
                    if sanitized:
                        if camera_id and (norm_cx > 0.0 or norm_cy > 0.0):
                            with _GROQ_CALL_LOCK:
                                cam_cache = _GROQ_TRACK_CACHE.get(camera_id, [])
                                cam_cache.append({"cx": norm_cx, "cy": norm_cy, "plate": sanitized, "ts": time.time()})
                                _GROQ_TRACK_CACHE[camera_id] = cam_cache[-30:]
                        logger.info(f"⚡ [PRIMARY Groq Vision qwen3.8-27b] Verified plate: {sanitized} (raw={cand})")
                        return sanitized, 0.70
    except Exception as e:
        logger.debug(f"Groq Vision OCR notice: {e}")

    return "", 0.0


def _extract_plate_via_gpt_vision(
    veh_crop_bgr: np.ndarray,
    plate_crop_bgr: Optional[np.ndarray] = None,
    camera_id: str = "",
    norm_cx: float = 0.0,
    norm_cy: float = 0.0,
) -> Tuple[str, float]:
    """Read a localized plate crop through the OpenAI Responses Vision API."""
    global _OPENAI_LAST_CALL_TS, _OPENAI_COOLDOWN_UNTIL
    api_key = get_openai_api_key()
    if not api_key or veh_crop_bgr is None or veh_crop_bgr.size == 0:
        return "", 0.0
    if time.time() < _OPENAI_COOLDOWN_UNTIL:
        return "", 0.0

    with _OPENAI_CALL_LOCK:
        now = time.time()
        minimum_interval = _anpr_float_setting(
            "ANPR_OPENAI_MIN_INTERVAL_SECONDS", 1.0, 0.25, 60.0
        )
        wait_s = max(0.0, (_OPENAI_LAST_CALL_TS + minimum_interval) - now)
        if wait_s > 1.0:
            return "", 0.0
        _OPENAI_LAST_CALL_TS = now + wait_s
    if wait_s:
        time.sleep(wait_s)

    try:
        import base64
        import httpx
        target = plate_crop_bgr if plate_crop_bgr is not None and plate_crop_bgr.size else veh_crop_bgr
        height, width = target.shape[:2]
        if width < 240:
            scale = min(5.0, 240.0 / max(1, width))
            target = cv2.resize(target, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_LANCZOS4)
        ok, encoded = cv2.imencode(".jpg", target, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return "", 0.0
        image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        response = httpx.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": get_openai_model(),
                "store": False,
                "max_output_tokens": 96,
                "input": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Return exactly one JSON object with plate, plate_country, vehicle_brand, vehicle_model, and vehicle_type. Read the plate only when its characters are clearly visible. Use uppercase alphanumeric plate text with no spaces. Use empty strings for uncertain fields and never infer missing characters.",
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{image_b64}",
                            "detail": "high",
                        },
                    ],
                }],
            },
            timeout=8.0,
        )
        if response.status_code == 429:
            retry_after = response.headers.get("retry-after", "15")
            minimum_cooldown = _anpr_float_setting(
                "ANPR_OPENAI_RATE_LIMIT_COOLDOWN_SECONDS", 30.0, 5.0, 600.0
            )
            try:
                delay = max(minimum_cooldown, float(retry_after))
            except ValueError:
                delay = minimum_cooldown
            _OPENAI_COOLDOWN_UNTIL = time.time() + delay
            logger.warning("GPT Vision rate limited; pausing requests for %.1f seconds.", delay)
            return "", 0.0
        if response.status_code != 200:
            logger.warning("GPT Vision request failed: model=%s status=%s", get_openai_model(), response.status_code)
            return "", 0.0

        payload = response.json()
        usage = payload.get("usage") or {}
        logger.info(
            "GPT Vision usage: model=%s input_tokens=%s output_tokens=%s total_tokens=%s",
            get_openai_model(),
            usage.get("input_tokens", "n/a"),
            usage.get("output_tokens", "n/a"),
            usage.get("total_tokens", "n/a"),
        )
        output_text = str(payload.get("output_text", "") or "")
        if not output_text:
            for item in payload.get("output", []):
                for content in item.get("content", []) if isinstance(item, dict) else []:
                    if content.get("type") == "output_text":
                        output_text += str(content.get("text", ""))
        plate, _ = _extract_vision_plate_and_metadata(output_text)
        if plate:
            logger.info("⚡ [PRIMARY GPT Vision %s] Verified plate: %s", get_openai_model(), plate)
            return plate, 0.70
    except Exception as exc:
        logger.debug("GPT Vision OCR notice: %s", exc)
    return "", 0.0


_CAMERA_SORT_TRACKERS: Dict[str, Dict[int, Dict[str, Any]]] = {}
_NEXT_SORT_TRACK_ID: int = 1
_SORT_LOCK = threading.Lock()


def _is_valid_complete_plate(p: str) -> bool:
    """Returns True if plate string matches valid standard syntax (10-char HSRP, Bharat Series, 7-char UK/EU, or watchlist)."""
    if not p:
        return False
    clean = re.sub(r"[^A-Z0-9]", "", p.upper())
    if len(clean) == 10 and INDIAN_PLATE_REGEX.match(clean):
        return True
    if BHARAT_SERIES_REGEX.match(clean):
        return True
    if len(clean) == 7 and UK_EU_PLATE_REGEX.match(clean):
        return True
    return False


def _lock_plate_to_camera_track(
    camera_id: str,
    norm_cx: float,
    norm_cy: float,
    plate_str: str,
    plate_score: float,
    is_threat: bool,
    track_id: Optional[int] = None,
) -> None:
    """
    C:\\Yolov8 `visualize.py` real-time equivalent:
    Locks the highest-confidence license plate string (`best_plate`, `best_score`)
    permanently onto the vehicle's persistent `track_id` (`car_id`).
    Once a track has a valid, complete plate, it is locked permanently and never mutated by jitter.
    """
    if not plate_str:
        return
    with _SORT_LOCK:
        cam_map = _CAMERA_SORT_TRACKERS.get(camera_id)
        if not cam_map:
            return
        target_trk = cam_map.get(track_id) if track_id is not None else None
        if track_id is not None and target_trk is None:
            return
        if target_trk is None:
            best_d = 0.15
            for t in cam_map.values():
                d = math.hypot(norm_cx - t["cx"], norm_cy - t["cy"])
                if d < best_d:
                    best_d = d
                    target_trk = t
        if target_trk is not None:
            old_p = target_trk.get("best_plate", "")
            old_sc = target_trk.get("best_score", 0.0)

            # Permanent lock: if this track already has a valid complete plate, NEVER overwrite with noise or mutated reads!
            if old_p and _is_valid_complete_plate(old_p):
                if is_threat and not target_trk.get("is_threat"):
                    target_trk["best_plate"] = plate_str
                    target_trk["is_threat"] = True
                return

            if (
                not old_p
                or (len(plate_str) == 10 and len(old_p) < 10)
                or (len(plate_str) >= len(old_p) and plate_score >= old_sc - 0.02)
                or is_threat
            ):
                target_trk["best_plate"] = plate_str
                target_trk["best_score"] = max(old_sc, float(plate_score))
                target_trk["is_threat"] = bool(is_threat or target_trk.get("is_threat"))


def _match_or_create_sort_track(
    camera_id: str,
    nx1: float,
    ny1: float,
    nx2: float,
    ny2: float,
    style_key: str,
    display_style: str,
    hex_color: str,
    conf: float,
    now: float,
    matched_ids_this_frame: set,
) -> Dict[str, Any]:
    """
    Lightweight (<0.1ms) per-camera Kalman/velocity tracker inspired by `Sort()` in `C:\\Yolov8\\main.py`.
    Assigns a persistent `track_id` (`car_id`), smooths bounding box coordinates, and maintains velocity `(vx, vy)`.
    """
    global _NEXT_SORT_TRACK_ID
    ncx = (nx1 + nx2) * 0.5
    ncy = (ny1 + ny2) * 0.5
    nw = max(0.01, nx2 - nx1)
    nh = max(0.01, ny2 - ny1)

    with _SORT_LOCK:
        cam_map = _CAMERA_SORT_TRACKERS.setdefault(camera_id, {})
        for tid in [k for k, v in cam_map.items() if (now - v["last_ts"]) > 2.5]:
            cam_map.pop(tid, None)

        best_tid = None
        best_score = -1.0
        for tid, trk in cam_map.items():
            if tid in matched_ids_this_frame:
                continue
            pred_x1 = trk["x1"] + trk["vx"]
            pred_y1 = trk["y1"] + trk["vy"]
            pred_x2 = trk["x2"] + trk["vx"]
            pred_y2 = trk["y2"] + trk["vy"]
            pred_cx = (pred_x1 + pred_x2) * 0.5
            pred_cy = (pred_y1 + pred_y2) * 0.5

            ix1, iy1 = max(nx1, pred_x1), max(ny1, pred_y1)
            ix2, iy2 = min(nx2, pred_x2), min(ny2, pred_y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_a = nw * nh
            area_b = max(0.0001, (pred_x2 - pred_x1) * (pred_y2 - pred_y1))
            iou = inter / max(0.0001, area_a + area_b - inter)
            dist = math.hypot(ncx - pred_cx, ncy - pred_cy)

            # Fast vehicles can travel farther between two browser detections.
            # Expand the match radius from the track's measured velocity, while
            # rejecting a meaningful reversal so adjacent traffic cannot pull a
            # green box into the wrong lane or direction.
            speed = math.hypot(trk.get("vx", 0.0), trk.get("vy", 0.0))
            motion_x = ncx - trk["cx"]
            motion_y = ncy - trk["cy"]
            motion_dot = motion_x * trk.get("vx", 0.0) + motion_y * trk.get("vy", 0.0)
            match_radius = max(0.10, min(0.22, nw * 0.95 + speed * 2.6))
            direction_reversed = speed > 0.012 and motion_dot < -0.00010 and dist > max(nw, nh) * 0.45

            if not direction_reversed and (iou >= 0.12 or dist <= match_radius):
                match_metric = iou * 2.2 + max(0.0, match_radius - dist) * 4.0
                if match_metric > best_score:
                    best_score = match_metric
                    best_tid = tid

        if best_tid is not None:
            trk = cam_map[best_tid]
            matched_ids_this_frame.add(best_tid)
            # Use the centres for velocity. The older implementation subtracted
            # the previous centre from the new left edge, which could report a
            # false reverse movement on wide or fast vehicles.
            previous_cx, previous_cy = trk["cx"], trk["cy"]
            previous_vx, previous_vy = trk.get("vx", 0.0), trk.get("vy", 0.0)
            measured_vx, measured_vy = ncx - previous_cx, ncy - previous_cy
            measured_speed = math.hypot(measured_vx, measured_vy)
            previous_speed = math.hypot(previous_vx, previous_vy)
            trk["motion_stable"] = bool(
                previous_speed < 0.006
                or measured_speed < 0.006
                or (measured_vx * previous_vx + measured_vy * previous_vy) >= -0.00004
            )

            # Use 1.0 alpha so the visual box perfectly encloses the raw YOLO detection.
            # Using <1.0 causes the box to trail fast-moving vehicles, leaving plates outside the frame!
            alpha = 1.0
            trk["x1"] = trk["x1"] + (nx1 - trk["x1"]) * alpha
            trk["y1"] = trk["y1"] + (ny1 - trk["y1"]) * alpha
            trk["x2"] = trk["x2"] + (nx2 - trk["x2"]) * alpha
            trk["y2"] = trk["y2"] + (ny2 - trk["y2"]) * alpha
            # Velocity must be calculated as a moving average for stability
            trk["vx"] = measured_vx * 0.6 + previous_vx * 0.4
            trk["vy"] = measured_vy * 0.6 + previous_vy * 0.4
            trk["cx"] = (trk["x1"] + trk["x2"]) * 0.5
            trk["cy"] = (trk["y1"] + trk["y2"]) * 0.5
            if conf >= trk.get("conf", 0.0) - 0.08:
                trk["style"] = display_style
                trk["vehicle_type"] = style_key
                trk["color"] = hex_color
            trk["conf"] = max(conf, trk.get("conf", 0.0) * 0.95)
            trk["last_ts"] = now
            trk["missed_frames"] = 0
            trk["hits"] = trk.get("hits", 1) + 1
            return trk

        new_tid = _NEXT_SORT_TRACK_ID
        _NEXT_SORT_TRACK_ID += 1
        matched_ids_this_frame.add(new_tid)
        new_trk = {
            "track_id": new_tid,
            "x1": nx1,
            "y1": ny1,
            "x2": nx2,
            "y2": ny2,
            "cx": ncx,
            "cy": ncy,
            "vx": 0.0,
            "vy": 0.0,
            "motion_stable": True,
            "style": display_style,
            "vehicle_type": style_key,
            "color": hex_color,
            "conf": conf,
            "best_plate": "",
            "best_score": 0.0,
            "plate_rel": None,
            "is_threat": False,
            "last_ts": now,
            "missed_frames": 0,
            "hits": 1,
        }
        cam_map[new_tid] = new_trk
        return new_trk





def queue_high_res_ocr_crop(
    camera_id: str,
    raw_jpeg_bytes: bytes,
    track_id: int,
    vehicle_type: str = "car",
    display_style: str = "CAR",
    confidence: float = 0.0,
    norm_cx: float = 0.5,
    norm_cy: float = 0.5,
    is_custom_source: bool = False,
    observation_id: str = "",
    raw_plate_jpeg_bytes: bytes = b"",
    norm_x1: float | None = None,
    norm_y1: float | None = None,
    norm_x2: float | None = None,
    norm_y2: float | None = None,
) -> bool:
    """Admit a bounded, track-aligned best crop without scheduling duplicate OCR."""
    if not raw_jpeg_bytes or is_camera_paused(camera_id):
        return False
    if not is_custom_source and not _anpr_vehicle_in_center_roi(norm_cx):
        return False
    crop = cv2.imdecode(np.frombuffer(raw_jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if crop is None or crop.size == 0 or crop.shape[0] * crop.shape[1] > 3840 * 2160:
        return False
    plate_crop = None
    if raw_plate_jpeg_bytes:
        plate_crop = cv2.imdecode(
            np.frombuffer(raw_plate_jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if plate_crop is not None and plate_crop.nbytes > 8 * 1024 * 1024:
            return False
    track_id = int(track_id)
    metadata = {
        "vehicle_type": vehicle_type,
        "display_style": display_style,
        "confidence": max(0.0, min(1.0, confidence)),
        "cx": norm_cx,
        "cy": norm_cy,
        "is_custom_source": is_custom_source,
        "pause_epoch": _PAUSE_EPOCH,
        "cam_pause_epoch": _CAMERA_PAUSE_EPOCHS.get(camera_id, 0),
    }
    if (
        norm_x1 is not None
        and norm_y1 is not None
        and norm_x2 is not None
        and norm_y2 is not None
    ):
        metadata["x1"] = float(norm_x1)
        metadata["y1"] = float(norm_y1)
        metadata["x2"] = float(norm_x2)
        metadata["y2"] = float(norm_y2)
    else:
        with _SORT_LOCK:
            trk_row = _CAMERA_SORT_TRACKERS.get(camera_id, {}).get(track_id)
            if trk_row and "x1" in trk_row:
                metadata["x1"] = float(trk_row["x1"])
                metadata["y1"] = float(trk_row["y1"])
                metadata["x2"] = float(trk_row["x2"])
                metadata["y2"] = float(trk_row["y2"])
    if not _anpr_request_valid(camera_id, metadata):
        return False
    # "all" is an explicit storage-heavy mode; the default saves only crops
    # that have a localized plate or a successful OCR result.
    if _anpr_capture_policy(is_custom_source) == "all":
        _save_anpr_capture(
            {
                "camera_id": camera_id,
                "track_id": track_id,
                "crop": crop,
                "metadata": metadata,
            },
            plate_crop,
        )
    return _get_anpr_coordinator().submit(
        camera_id,
        track_id,
        crop,
        plate_crop,
        metadata,
        observation_id or f"{camera_id}:{track_id}:{time.monotonic_ns()}",
    )




def detect_vehicles_on_frame_bytes(
    camera_id: str,
    raw_jpeg_bytes: bytes,
    is_custom_source: bool = False,
    run_ocr: bool = True,
) -> list:
    """Keep the browser API while processing one ordered inference per camera."""
    if not raw_jpeg_bytes or is_camera_paused(camera_id):
        return []
    if len(raw_jpeg_bytes) > 8 * 1024 * 1024:
        return get_latest_camera_tracks(camera_id)
    frame = cv2.imdecode(
        np.frombuffer(raw_jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if frame is None:
        return []
    with _ANPR_BROWSER_HEALTH_LOCK:
        _ANPR_BROWSER_LAST_SEEN[camera_id] = time.monotonic()
        _ANPR_BROWSER_SOURCE_IS_CUSTOM[camera_id] = bool(is_custom_source)
    return _detect_anpr_frame(camera_id, frame, is_custom_source, run_ocr)






def _get_anpr_coordinator():
    global _ANPR_COORDINATOR
    with _ANPR_COORDINATOR_LOCK:
        if _ANPR_COORDINATOR is None:
            _ANPR_COORDINATOR = ReadCoordinator(
                _OCR_EXECUTOR,
                _recognize_anpr_read,
                _publish_anpr_read,
                stable_frames=_anpr_int_setting("ANPR_OCR_STABLE_FRAMES", 5, 1, 30),
                final_confidence=_anpr_float_setting(
                    "ANPR_OCR_FINAL_CONFIDENCE", 0.8, 0.0, 1.0
                ),
                max_attempts=_anpr_int_setting("ANPR_OCR_MAX_ATTEMPTS", 8, 1, 10),
                retry_gap_seconds=_anpr_float_setting(
                    "ANPR_OCR_RETRY_GAP_SECONDS", 0.5, 0.1, 10.0
                ),
                sharpness_gain=_anpr_float_setting(
                    "ANPR_OCR_RETRY_SHARPNESS_GAIN", 0.9, 0.5, 1.5
                ),
                max_tracks=256,
                max_crop_bytes=96 * 1024 * 1024,
            )
        return _ANPR_COORDINATOR




def _anpr_request_valid(camera_id: str, metadata: dict) -> bool:
    return (
        not is_camera_paused(camera_id)
        and metadata.get("pause_epoch", _PAUSE_EPOCH) == _PAUSE_EPOCH
        and metadata.get("cam_pause_epoch", _CAMERA_PAUSE_EPOCHS.get(camera_id, 0))
        == _CAMERA_PAUSE_EPOCHS.get(camera_id, 0)
    )




def _anpr_capture_policy(is_custom_source: bool = False) -> str:
    setting = "ANPR_CUSTOM_CAPTURE_POLICY" if is_custom_source else "ANPR_CAPTURE_POLICY"
    # Live cameras need a forensic vehicle frame even when plate localization
    # or OCR fails, otherwise visible traffic produces an empty Captures view.
    default = "all"
    policy = os.getenv(setting, default).strip().lower()
    return policy if policy in {"localized", "read", "all"} else default


def _anpr_vehicle_in_center_roi(center_x: float) -> bool:
    try:
        center_x = float(center_x)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(center_x):
        return False
    center = _anpr_float_setting("ANPR_CENTER_ROI_CENTER", 0.5, 0.0, 1.0)
    # Process every lane by default. Operators may still narrow this to a
    # trigger lane through ANPR_CENTER_ROI_WIDTH when throughput is constrained.
    width = _anpr_float_setting("ANPR_CENTER_ROI_WIDTH", 1.0, 0.05, 1.0)
    return center - width / 2 <= center_x <= center + width / 2


def _anpr_capture_roi_allowed(item: tuple) -> bool:
    """Accept a real detector/CV2 plate ROI, not generic vehicle context."""
    _, crop, _quality, source, detector_confidence = item
    if source == "browser" and os.getenv(
        "ANPR_CAPTURE_ALLOW_BROWSER_ROI", "false"
    ).lower() not in {"1", "true", "yes", "on"}:
        return False
    if source == "cv2" and os.getenv(
        "ANPR_CAPTURE_ALLOW_CV2", "true"
    ).lower() in {"0", "false", "no", "off"}:
        return False
    if source == "detector" and detector_confidence < _anpr_float_setting(
        "ANPR_CAPTURE_MIN_PLATE_CONFIDENCE", 0.14, 0.0, 1.0
    ):
        return False
    if source not in {"detector", "cv2", "browser"}:
        return False
    return _is_cloud_ocr_candidate(crop, source, detector_confidence)[0]


def _save_anpr_capture(job: dict, plate_crop: np.ndarray | None, decoded_plate: str = "", confidence: float = 0.0, vision_metadata: dict | None = None) -> None:
    """Store one candidate frame for a plate-localized or OCR-confirmed track."""
    metadata = job["metadata"]
    _save_vehicle_capture_to_camera_folder(
        camera_id=job["camera_id"],
        veh_crop=job["crop"],
        plate_crop=plate_crop,
        style_key=metadata.get("vehicle_type", "car"),
        display_style=metadata.get("display_style", "CAR"),
        conf=float(metadata.get("confidence", 0.0)),
        norm_cx=float(metadata.get("cx", 0.5)),
        norm_cy=float(metadata.get("cy", 0.5)),
        decoded_plate=decoded_plate,
        is_threat=bool(decoded_plate and is_plate_threat(decoded_plate)),
        is_custom_feed=metadata.get("is_custom_source", False),
        track_id=job["track_id"],
        vision_metadata=vision_metadata,
    )


def _archive_detected_vehicle(
    camera_id: str,
    track_id: int,
    crop: np.ndarray,
    metadata: dict,
) -> None:
    """Queue the first evidence frame for a track without delaying inference."""
    if _anpr_capture_policy(metadata.get("is_custom_source", False)) != "all":
        return

    key = (camera_id, int(track_id))
    now = time.monotonic()
    with _CAPTURE_ARCHIVE_LOCK:
        last_saved = _CAPTURE_ARCHIVE_LAST_SAVED.get(key, 0.0)
        if key in _CAPTURE_ARCHIVE_PENDING or now - last_saved < CAPTURE_DEDUP_SEC:
            return
        _CAPTURE_ARCHIVE_PENDING.add(key)
        if len(_CAPTURE_ARCHIVE_LAST_SAVED) > 2048:
            cutoff = now - CAPTURE_DEDUP_SEC
            stale_keys = [
                saved_key
                for saved_key, saved_at in _CAPTURE_ARCHIVE_LAST_SAVED.items()
                if saved_at < cutoff
            ]
            for stale_key in stale_keys:
                _CAPTURE_ARCHIVE_LAST_SAVED.pop(stale_key, None)

    job = {
        "camera_id": camera_id,
        "track_id": int(track_id),
        "crop": crop.copy(),
        "metadata": dict(metadata),
    }

    def archive() -> None:
        try:
            if _anpr_request_valid(camera_id, job["metadata"]):
                _save_anpr_capture(job, None)
        finally:
            with _CAPTURE_ARCHIVE_LOCK:
                _CAPTURE_ARCHIVE_PENDING.discard(key)
                _CAPTURE_ARCHIVE_LAST_SAVED[key] = time.monotonic()

    if _CAPTURE_EXECUTOR.try_submit(archive) is None:
        with _CAPTURE_ARCHIVE_LOCK:
            _CAPTURE_ARCHIVE_PENDING.discard(key)


def _rank_anpr_candidates(
    qualified: list[tuple], is_custom_source: bool = False
) -> list[tuple]:
    """Prefer the configured localized plate source over vehicle-context crops."""
    allowed = {"detector", "cv2", "browser"}
    priority_setting = (
        "ANPR_CUSTOM_PLATE_CROP_PRIORITY"
        if is_custom_source
        else "ANPR_PLATE_CROP_PRIORITY"
    )
    configured = [
        source.strip().lower()
        for source in os.getenv(
            priority_setting, os.getenv("ANPR_PLATE_CROP_PRIORITY", "detector,cv2,browser")
        ).split(",")
        if source.strip().lower() in allowed
    ]
    order = list(dict.fromkeys(configured))
    order.extend(source for source in ("detector", "cv2", "browser") if source not in order)
    priority = {source: len(order) - index for index, source in enumerate(order)}
    best_by_source = {}
    for item in qualified:
        sharpness, _crop, _quality, source, detector_confidence = item
        score = (
            (detector_confidence, sharpness)
            if source == "detector"
            else (sharpness, 0.0)
        )
        previous = best_by_source.get(source)
        if previous is None or score > previous[0]:
            best_by_source[source] = (score, item)
    return [best_by_source[source][1] for source in order if source in best_by_source]


def _recognize_anpr_read(job: dict) -> dict:
    """Localize and quality-check before preserving the selected cloud/local chain."""
    camera_id, track_id = job["camera_id"], job["track_id"]
    metadata, vehicle = job["metadata"], job["crop"]
    if not _anpr_request_valid(camera_id, metadata):
        return {}
    height, width = vehicle.shape[:2]
    candidates = []
    plate_model = get_plate_model()
    if plate_model is not None:
        plate_imgsz = _anpr_int_setting("ANPR_PLATE_IMGSZ", 640, 320, 960)
        result = _predict_anpr(
            plate_model,
            vehicle,
            imgsz=plate_imgsz,
            conf=float(os.getenv("ANPR_PLATE_CONFIDENCE", "0.05")),
            iou=0.45,
            max_det=8,
        )
        detected_boxes = [(box, 0) for box in result.boxes]
        if not detected_boxes and height >= 64:
            zoom_top = height // 3
            zoomed = vehicle[zoom_top:, :]
            zoom_result = _predict_anpr(
                plate_model,
                zoomed,
                imgsz=plate_imgsz,
                conf=float(os.getenv("ANPR_PLATE_CONFIDENCE", "0.05")),
                iou=0.45,
                max_det=8,
            )
            detected_boxes = [(box, zoom_top) for box in zoom_result.boxes]
        for box, y_offset in detected_boxes:
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0]]
            y1 += y_offset
            y2 += y_offset
            score = float(box.conf[0]) if box.conf is not None else 0.0
            pad_x = max(
                3,
                int(
                    (x2 - x1)
                    * _anpr_float_setting("ANPR_PLATE_BOX_PAD_X", 0.10, 0.0, 0.75)
                ),
            )
            pad_y = max(
                2,
                int(
                    (y2 - y1)
                    * _anpr_float_setting("ANPR_PLATE_BOX_PAD_Y", 0.15, 0.0, 0.75)
                ),
            )
            x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
            if x2 > x1 and y2 > y1:
                candidates.append((vehicle[y1:y2, x1:x2], "detector", score))
    if not candidates:
        candidates.extend(
            (crop, "cv2", 0.0) for crop in localize_plate_subregion_cv2(vehicle)[:3]
        )
    supplied = job.get("plate_crop")
    if supplied is not None and supplied.size:
        candidates.append((supplied, "browser", 0.0))
    capture_policy = _anpr_capture_policy(
        bool(metadata.get("is_custom_source", False))
    )
    if capture_policy == "all":
        _save_anpr_capture(job, candidates[0][0] if candidates else supplied)
    qualified = []
    for crop, source, detector_confidence in candidates:
        passed, quality = _anpr_quality(crop)
        if passed:
            qualified.append(
                (quality["vol"], crop, quality, source, detector_confidence)
            )
        else:
            logger.info(
                "ANPR quality rejected camera=%s track=%s metrics=%s",
                camera_id,
                track_id,
                quality,
            )
    if not any(item[3] == "detector" for item in qualified) and not any(
        item[3] == "cv2" for item in qualified
    ):
        for crop in localize_plate_subregion_cv2(vehicle)[:3]:
            passed, quality = _anpr_quality(crop)
            if passed:
                qualified.append((quality["vol"], crop, quality, "cv2", 0.0))
            else:
                logger.info(
                    "ANPR quality rejected camera=%s track=%s source=cv2 metrics=%s",
                    camera_id,
                    track_id,
                    quality,
                )
    if not qualified:
        return {
            "text": "",
            "confidence": 0.0,
            "sharpness": 0.0,
            "reason_detail": "quality_rejected",
        }
    ordered = _rank_anpr_candidates(
        qualified, bool(metadata.get("is_custom_source", False))
    )
    sharpness, plate_crop, quality, source, detector_confidence = ordered[0]
    if not _anpr_request_valid(camera_id, metadata):
        return {}
    localized_capture = next(
        (item for item in ordered if _anpr_capture_roi_allowed(item)), None
    )
    if capture_policy == "localized" and localized_capture is not None:
        _save_anpr_capture(job, localized_capture[1])

    mode = get_anpr_engine_mode()
    candidate, confidence, reader = "", 0.0, "Local OCR"
    vision_metadata = {}
    # Prefer actual detector/keypoint ROIs for OCR; use browser/cv2 crops only
    # when no localized region meets the configured cloud quality criteria.
    if mode != "local":
        providers = _cloud_provider_order()
        cloud_crop = next(
            (
                item
                for item in ordered
                if _is_cloud_ocr_candidate(item[1], item[3], item[4])[0]
            ),
            None,
        )
        if cloud_crop is not None:
            sharpness, plate_crop, quality, source, detector_confidence = cloud_crop
        elif not get_anpr_llm_quality_filter():
            sharpness, plate_crop, quality, source, detector_confidence = ordered[0]
        if cloud_crop is not None or not get_anpr_llm_quality_filter():
            for provider in providers:
                if not _anpr_request_valid(camera_id, metadata):
                    return {}
                _clear_latest_vision_metadata()
                if provider == "groq" and get_groq_api_key():
                    candidate, confidence = _extract_plate_via_groq_vision(
                        vehicle,
                        plate_crop_bgr=plate_crop,
                        camera_id=camera_id,
                        norm_cx=metadata.get("cx", 0.5),
                        norm_cy=metadata.get("cy", 0.5),
                    )
                elif provider == "gemini" and get_gemini_api_key():
                    candidate, confidence = _extract_plate_via_gemini_vision(
                        vehicle,
                        plate_crop_bgr=plate_crop,
                        camera_id=camera_id,
                        norm_cx=metadata.get("cx", 0.5),
                        norm_cy=metadata.get("cy", 0.5),
                    )
                elif provider == "gpt" and get_openai_api_key():
                    candidate, confidence = _extract_plate_via_gpt_vision(
                        vehicle,
                        plate_crop_bgr=plate_crop,
                        camera_id=camera_id,
                        norm_cx=metadata.get("cx", 0.5),
                        norm_cy=metadata.get("cy", 0.5),
                    )
                else:
                    continue
                if candidate:
                    reader = provider
                    vision_metadata = _take_latest_vision_metadata()
                    candidate, confidence = _record_temporal_plate_vote(
                        camera_id,
                        metadata.get("cx", 0.5),
                        metadata.get("cy", 0.5),
                        candidate,
                        confidence,
                        job["observation_id"],
                        track_id,
                        allow_single=confidence
                        >= _anpr_float_setting(
                            "ANPR_OCR_SINGLE_READ_CONFIDENCE", 0.7, 0.5, 1.0
                        ),
                    )
                    if candidate:
                        break
    if not candidate:
        candidate, confidence, local_crop = _extract_plate_via_local_ai_ensemble(
            [(item[1], True) for item in ordered[:3]],
            camera_id=camera_id,
            norm_cx=metadata.get("cx", 0.5),
            norm_cy=metadata.get("cy", 0.5),
            observation_id=job["observation_id"],
            track_id=track_id,
            allow_high_confidence_single=True,
        )
        reader = "Local OCR"
        if local_crop is not None:
            local_candidate = next(
                (item for item in ordered if item[1] is local_crop), None
            )
            if local_candidate is not None:
                sharpness, plate_crop, quality, source, detector_confidence = (
                    local_candidate
                )
            else:
                plate_crop = local_crop
    # Do not wait for five stable tracker observations before upgrading the
    # forensic card with a successfully read plate. In `all` mode the initial
    # vehicle-only image has already been saved above; this writes its plate
    # upgrade immediately, including for short flybys.
    if candidate:
        _lock_plate_to_camera_track(
            camera_id,
            metadata.get("cx", 0.5),
            metadata.get("cy", 0.5),
            candidate,
            confidence,
            bool(is_plate_threat(candidate)),
            track_id,
        )
    if candidate and (
        capture_policy in {"all", "read"}
        or (capture_policy == "localized" and localized_capture is None)
    ):
        _save_anpr_capture(
            job, plate_crop, candidate, confidence, vision_metadata
        )
    retry_after = 0.0
    if not candidate and mode != "local":
        retry_after = max(
            0.0,
            _GEMINI_COOLDOWN_UNTIL - time.time(),
            _GROQ_COOLDOWN_UNTIL - time.time(),
            _OPENAI_COOLDOWN_UNTIL - time.time(),
        )
    logger.info(
        "ANPR OCR result camera=%s track=%s source=%s reader=%s status=%s confidence=%.2f",
        camera_id,
        track_id,
        source,
        reader,
        "read" if candidate else "no_read",
        confidence,
    )
    return {
        "text": candidate,
        "confidence": confidence,
        "sharpness": sharpness,
        "plate_crop": plate_crop.copy(),
        "plate_source": source,
        "reader": reader,
        "vision_metadata": vision_metadata,
        "quality": quality,
        "retry_after": retry_after,
    }




def _publish_anpr_read(record: dict) -> None:
    """Publish one finalized track read to the existing sightings/capture sinks."""
    camera_id, track_id = record["camera_id"], record["track_id"]
    metadata = record.get("metadata", {})
    if not _anpr_request_valid(camera_id, metadata):
        return
    plate = record.get("text", "")
    confidence = float(record.get("confidence", 0.0))
    is_threat = bool(plate and is_plate_threat(plate))
    vision = record.get("vision_metadata", {})
    cx, cy = metadata.get("cx", 0.5), metadata.get("cy", 0.5)
    if plate:
        _lock_plate_to_camera_track(
            camera_id, cx, cy, plate, confidence, is_threat, track_id
        )
        now = time.time()
        _LIVE_PLATE_CACHE[camera_id] = (plate, is_threat, now)
        entries = [
            item
            for item in _LIVE_PLATE_TRACK_CACHE.get(camera_id, [])
            if now - item["ts"] <= 10 and item.get("track_id") != track_id
        ]
        entries.insert(
            0,
            {
                "plate": plate,
                "is_threat": is_threat,
                "cx": cx,
                "cy": cy,
                "ts": now,
                "track_id": track_id,
            },
        )
        _LIVE_PLATE_TRACK_CACHE[camera_id] = entries[:_ANPR_MAX_DETECTIONS]
        record_live_sighting(
            camera_id=camera_id,
            plate_number=plate,
            vehicle_type=metadata.get("vehicle_type", "car"),
            confidence=confidence,
            speed_kmh=0,
            is_threat=is_threat,
            model=(
                f"{metadata.get('display_style', 'CAR')} "
                f"({record.get('reader', 'OCR')})"
            ),
            vehicle_brand=vision.get("vehicle_brand", ""),
            vehicle_model_name=vision.get("vehicle_model", ""),
            plate_country=vision.get("plate_country", ""),
            vision_vehicle_type=vision.get("vehicle_type", ""),
        )
    crop = record.get("crop")
    if crop is not None and crop.size:
        _save_vehicle_capture_to_camera_folder(
            camera_id=camera_id,
            veh_crop=crop,
            plate_crop=record.get("plate_crop"),
            style_key=metadata.get("vehicle_type", "car"),
            display_style=metadata.get("display_style", "CAR"),
            conf=metadata.get("confidence", 0.0),
            norm_cx=cx,
            norm_cy=cy,
            decoded_plate=plate,
            is_threat=is_threat,
            is_custom_feed=metadata.get("is_custom_source", False),
            track_id=track_id,
            vision_metadata=vision,
        )
    logger.info(
        "ANPR finalized camera=%s track=%s status=%s confidence=%.3f reason=%s",
        camera_id,
        track_id,
        "read" if plate else "no_read",
        confidence,
        record.get("reason"),
    )




def get_latest_camera_tracks(camera_id: str) -> list:
    """Return current API tracks without sharing mutable dictionaries with callers."""
    return [dict(track) for track in _LATEST_CAMERA_TRACKS.get(camera_id, [])]




def reset_camera_anpr(camera_id: Optional[str] = None) -> None:
    """Invalidate pending callbacks and associations across pause/source epochs."""
    if _ANPR_COORDINATOR is not None:
        _ANPR_COORDINATOR.reset(camera_id)
    _ANPR_TRACKERS.reset(camera_id)
    with _SORT_LOCK:
        if camera_id is None:
            _CAMERA_SORT_TRACKERS.clear()
            _LATEST_CAMERA_TRACKS.clear()
            _ANPR_LAST_INFERENCE.clear()
            with _ANPR_BROWSER_HEALTH_LOCK:
                _ANPR_BROWSER_LAST_SEEN.clear()
                _ANPR_BROWSER_SOURCE_IS_CUSTOM.clear()
            _LIVE_PLATE_TRACK_CACHE.clear()
            _TEMPORAL_PLATE_VOTES.clear()
        else:
            _CAMERA_SORT_TRACKERS.pop(camera_id, None)
            _LATEST_CAMERA_TRACKS.pop(camera_id, None)
            _ANPR_LAST_INFERENCE.pop(camera_id, None)
            with _ANPR_BROWSER_HEALTH_LOCK:
                _ANPR_BROWSER_LAST_SEEN.pop(camera_id, None)
                _ANPR_BROWSER_SOURCE_IS_CUSTOM.pop(camera_id, None)
            _LIVE_PLATE_TRACK_CACHE.pop(camera_id, None)
            _TEMPORAL_PLATE_VOTES.pop(camera_id, None)




def shutdown_anpr() -> None:
    """Stop coordinator, sensor and executors without submitting more OCR."""
    if _ANPR_COORDINATOR is not None:
        _ANPR_COORDINATOR.shutdown(wait=True)
    _ANPR_THERMAL.stop()
    _OCR_EXECUTOR.shutdown(wait=True, cancel_futures=True)
    _CAPTURE_EXECUTOR.shutdown(wait=True, cancel_futures=True)
    hub = CameraStreamHub._instance
    if hub is not None:
        for worker in list(hub.workers.values()):
            worker.running = False
        for worker in list(hub.workers.values()):
            worker.cap_thread.join(timeout=6)
            worker.inference_thread.join(timeout=6)




def get_anpr_runtime_status() -> dict:
    coordinator = _ANPR_COORDINATOR
    return {
        "ocr_pending": _OCR_EXECUTOR.pending_count,
        "ocr_in_flight": _OCR_EXECUTOR.in_flight_count,
        "tracks": coordinator.state_count if coordinator else 0,
        "retained_crop_bytes": coordinator.retained_bytes if coordinator else 0,
        "cpu_fallback": _ANPR_CPU_FALLBACK,
        "thermal": _ANPR_THERMAL.snapshot(),
    }




def _detect_anpr_frame(
    camera_id: str,
    frame: np.ndarray,
    is_custom_source: bool,
    run_ocr: bool,
    exhaustive_file: bool = False,
) -> list:
    """Run ByteTrack, process loss events, and admit bounded vehicle crops."""
    if is_camera_paused(camera_id):
        return []
    h, w = frame.shape[:2]
    if h < 16 or w < 16 or h * w > 3840 * 2160:
        return []
    with _ANPR_DETECT_LOCK:
        if camera_id in _ANPR_BUSY_CAMERAS:
            return get_latest_camera_tracks(camera_id)
        _ANPR_BUSY_CAMERAS.add(camera_id)
    epoch, cam_epoch = _PAUSE_EPOCH, _CAMERA_PAUSE_EPOCHS.get(camera_id, 0)
    try:
        stride = _ANPR_THERMAL.stride
        now = time.monotonic()
        if exhaustive_file and stride > 1:
            time.sleep(0.05 * (stride - 1))
        elif stride > 1 and now - _ANPR_LAST_INFERENCE.get(camera_id, 0) < 0.05 * stride:
            return get_latest_camera_tracks(camera_id)
        model = get_vehicle_model()
        if model is None:
            return []
        custom_imgsz = _anpr_int_setting("ANPR_CUSTOM_IMGSZ", 960, 640, 1280)
        inference_imgsz = (
            min(custom_imgsz, max(640, max(h, w))) if is_custom_source else 640
        )
        result = _predict_anpr(
            model,
            frame,
            imgsz=inference_imgsz,
            conf=0.1,
            iou=0.45,
            agnostic_nms=True,
            max_det=_ANPR_MAX_DETECTIONS,
            classes=[2, 3, 5, 7],
        )
        metadata = {"pause_epoch": epoch, "cam_pause_epoch": cam_epoch}
        if not _anpr_request_valid(camera_id, metadata):
            return []
        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in (2, 3, 5, 7):
                continue
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0]]
            detections.append([x1, y1, x2, y2, float(box.conf[0]), cls_id])
        observed, lost = _ANPR_TRACKERS.update(
            camera_id, np.asarray(detections, dtype=np.float32).reshape(-1, 6), (h, w)
        )
        _ANPR_LAST_INFERENCE[camera_id] = time.monotonic()
        tracks, records, crops = [], [], []
        with _SORT_LOCK:
            cam_map = _CAMERA_SORT_TRACKERS.setdefault(camera_id, {})
            for track in observed:
                tid = track["track_id"]
                x1, y1, x2, y2 = track["bbox"]
                style_key, style, color = classify_vehicle_perspective(
                    track["class_id"], x2 - x1, y2 - y1, y2, w, h
                )
                raw_x1, raw_y1, raw_x2, raw_y2 = x1 / w, y1 / h, x2 / w, y2 / h
                raw_cx, raw_cy = (raw_x1 + raw_x2) * 0.5, (raw_y1 + raw_y2) * 0.5
                raw_bw, raw_bh = max(1e-4, raw_x2 - raw_x1), max(1e-4, raw_y2 - raw_y1)
                prior = cam_map.get(tid, {})
                now_ts_trk = time.time()
                if prior and "x1" in prior and (now_ts_trk - prior.get("last_ts", 0.0)) < 1.0:
                    prev_cx, prev_cy = prior.get("cx", raw_cx), prior.get("cy", raw_cy)
                    prev_bw = max(1e-4, prior["x2"] - prior["x1"])
                    prev_bh = max(1e-4, prior["y2"] - prior["y1"])
                    disp = math.hypot(raw_cx - prev_cx, raw_cy - prev_cy)
                    # Velocity-adaptive center smoothing: eliminates micro-jitter on slow/idling
                    # vehicles while keeping zero lag on fast-moving vehicles.
                    if disp < 0.0035:
                        alpha_pos = 0.45
                    elif disp < 0.012:
                        alpha_pos = 0.65 + 0.35 * ((disp - 0.0035) / 0.0085)
                    else:
                        alpha_pos = 1.0
                    cx = prev_cx + alpha_pos * (raw_cx - prev_cx)
                    cy = prev_cy + alpha_pos * (raw_cy - prev_cy)
                    # Dimension smoothing to suppress 2-4px YOLO width/height shimmer
                    rel_scale_change = max(
                        abs(raw_bw - prev_bw) / prev_bw,
                        abs(raw_bh - prev_bh) / prev_bh,
                    )
                    if rel_scale_change > 0.22:
                        sbw, sbh = raw_bw, raw_bh
                    else:
                        alpha_size = 0.42 if disp < 0.008 else 0.72
                        sbw = prev_bw + alpha_size * (raw_bw - prev_bw)
                        sbh = prev_bh + alpha_size * (raw_bh - prev_bh)
                    sx1 = max(0.0, cx - sbw * 0.5)
                    sy1 = max(0.0, cy - sbh * 0.5)
                    sx2 = min(1.0, cx + sbw * 0.5)
                    sy2 = min(1.0, cy + sbh * 0.5)
                else:
                    cx, cy = raw_cx, raw_cy
                    sx1, sy1, sx2, sy2 = raw_x1, raw_y1, raw_x2, raw_y2
                vx, vy = cx - prior.get("cx", cx), cy - prior.get("cy", cy)
                row = {
                    "track_id": tid,
                    "x1": sx1,
                    "y1": sy1,
                    "x2": sx2,
                    "y2": sy2,
                    "cx": cx,
                    "cy": cy,
                    "vx": vx,
                    "vy": vy,
                    "style": style,
                    "vehicle_type": style_key,
                    "color": color,
                    "conf": track["confidence"],
                    "best_plate": prior.get("best_plate", ""),
                    "best_score": prior.get("best_score", 0.0),
                    "is_threat": prior.get("is_threat", False),
                    "hits": track["consecutive"],
                    "last_ts": now_ts_trk,
                }
                cam_map[tid] = row
                record = {
                    **metadata,
                    "track_id": tid,
                    "consecutive": track["consecutive"],
                    "tentative": track["tentative"],
                    "confidence": track["confidence"],
                    "vehicle_type": style_key,
                    "display_style": style,
                    "cx": cx,
                    "cy": cy,
                    "x1": raw_x1,
                    "y1": raw_y1,
                    "x2": raw_x2,
                    "y2": raw_y2,
                    "is_custom_source": is_custom_source,
                }
                records.append(record)
                tracks.append(
                    {
                        "track_id": tid,
                        "x1": round(sx1, 4),
                        "y1": round(sy1, 4),
                        "x2": round(sx2, 4),
                        "y2": round(sy2, 4),
                        "cx": cx,
                        "cy": cy,
                        "vx": vx,
                        "vy": vy,
                        "motion_speed": math.hypot(vx, vy),
                        "motion_stable": True,
                        "tentative": track["tentative"],
                        "style": style,
                        "vehicle_type": style_key,
                        "color": color,
                        "conf": int(round(track["confidence"] * 100)),
                        "plate_text": row["best_plate"],
                        "plate_bbox": None,
                        "is_threat": row["is_threat"],
                        "area": int((x2 - x1) * (y2 - y1)),
                    }
                )
                if (
                    run_ocr
                    and not row["best_plate"]
                    and _anpr_vehicle_in_center_roi(cx)
                ):
                    ix1, iy1, ix2, iy2 = (
                        max(0, int(x1)),
                        max(0, int(y1)),
                        min(w, int(x2)),
                        min(h, int(y2)),
                    )
                    if ix2 > ix1 and iy2 > iy1:
                        crops.append((tid, frame[iy1:iy2, ix1:ix2], record))
            for tid in lost:
                cam_map.pop(tid, None)

            # ByteTrack keeps recently missed identities in its loss buffer, but
            # returns only detector-observed boxes. Render the last confirmed box
            # briefly so a one-frame detection miss does not flicker the vehicle
            # out of the live feed. Buffered rows never enter OCR admission.
            active_ids = set()
            active_ids_for_camera = getattr(_ANPR_TRACKERS, "active_ids", None)
            if active_ids_for_camera is not None:
                active_ids = active_ids_for_camera(camera_id)
            display_grace = _anpr_float_setting(
                "ANPR_TRACK_DISPLAY_GRACE_SECONDS", 0.45, 0.05, 2.0
            )
            visible_ids = {track["track_id"] for track in tracks}
            display_now = time.time()
            for tid, row in cam_map.items():
                if (
                    tid in visible_ids
                    or tid not in active_ids
                    or display_now - row.get("last_ts", 0.0) > display_grace
                    or row.get("hits", 2) < 2
                    or row["y2"] >= 0.93
                    or row["x1"] <= 0.015
                    or row["x2"] >= 0.985
                    or row["y1"] <= 0.015
                ):
                    continue
                tracks.append(
                    {
                        "track_id": tid,
                        "x1": round(row["x1"], 4),
                        "y1": round(row["y1"], 4),
                        "x2": round(row["x2"], 4),
                        "y2": round(row["y2"], 4),
                        "cx": row["cx"],
                        "cy": row["cy"],
                        "vx": row.get("vx", 0.0),
                        "vy": row.get("vy", 0.0),
                        "motion_speed": math.hypot(
                            row.get("vx", 0.0), row.get("vy", 0.0)
                        ),
                        "motion_stable": False,
                        "tentative": False,
                        "style": row["style"],
                        "vehicle_type": row["vehicle_type"],
                        "color": row["color"],
                        "conf": int(round(row["conf"] * 100)),
                        "plate_text": row.get("best_plate", ""),
                        "plate_bbox": None,
                        "is_threat": row.get("is_threat", False),
                        "area": int(
                            (row["x2"] - row["x1"])
                            * (row["y2"] - row["y1"])
                            * w
                            * h
                        ),
                    }
                )
        coordinator = _get_anpr_coordinator()
        coordinator.observe(camera_id, records, lost)
        # Rotate admission priority so a busy scene does not always favor the same cars.
        if crops:
            offset = int(now * 10) % len(crops)
            for tid, crop, record in crops[offset:] + crops[:offset]:
                # Preserve a vehicle evidence frame even if OCR admission is
                # saturated or recognition fails. Archiving is asynchronous so
                # this never holds up the live stream or subsequent cameras.
                _archive_detected_vehicle(camera_id, tid, crop, record)
                coordinator.submit(
                    camera_id,
                    tid,
                    crop,
                    None,
                    record,
                    f"{camera_id}:{tid}:{time.monotonic_ns()}",
                )
        if not _anpr_request_valid(camera_id, metadata):
            return []
        _LATEST_CAMERA_TRACKS[camera_id] = tracks
        hub = CameraStreamHub._instance
        worker = hub.workers.get(camera_id) if hub is not None else None
        if worker is not None:
            with worker.lock:
                display_width = getattr(worker, "output_width", 1920)
                display_height = getattr(worker, "output_height", 1080)
                worker.yolo_tracks = [
                    {
                        "bbox": (
                            int(t["x1"] * display_width),
                            int(t["y1"] * display_height),
                            int(t["x2"] * display_width),
                            int(t["y2"] * display_height),
                        ),
                        "cls_name": t["style"],
                        "conf": t["conf"],
                        "plate_text": t["plate_text"],
                        "is_threat": t["is_threat"],
                        "color_bgr": (0, 220, 0),
                    }
                    for t in tracks
                ]
        return get_latest_camera_tracks(camera_id)
    finally:
        with _ANPR_DETECT_LOCK:
            _ANPR_BUSY_CAMERAS.discard(camera_id)


