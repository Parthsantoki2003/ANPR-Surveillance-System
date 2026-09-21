import pytest
import os
import sys
import numpy as np
from pathlib import Path

# Ensure backend directory is in sys.path
backend_dir = str(Path(__file__).resolve().parent.parent)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from utils.sentinel_client import SentinelCameraGridClient, DEFAULT_SURAT_CATALOG
from utils.yolov9_detector import YOLOv9Detector
from utils.video_processor import VideoProcessor

def test_sentinel_client_url_construction():
    client = SentinelCameraGridClient(
        email="operator%40sentinel.corp",
        password="secret_pass",
        ip="103.250.160.189",
        hls_host="https://cctv.corp8.cloud",
        rtsp_port=8554,
        whep_port=8889
    )

    # 1. RTSP URL format
    rtsp_url = client.build_rtsp_url("cam04")
    assert rtsp_url == "rtsp://operator%40sentinel.corp:secret_pass@103.250.160.189:8554/stream/cam04"
    assert "rtsp_transport;tcp" in os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")

    # 2. HLS URL format
    hls_url = client.build_hls_url("cam04")
    assert hls_url == "https://cctv.corp8.cloud/cam04/index.m3u8"

    # 3. WHEP URL format
    whep_url = client.build_whep_url("cam04")
    assert whep_url == "http://operator%40sentinel.corp:secret_pass@103.250.160.189:8889/stream/cam04/whep"

@pytest.mark.asyncio
async def test_sentinel_catalog_loading():
    client = SentinelCameraGridClient()
    catalog = await client.fetch_camera_catalog()
    assert len(catalog) >= 10
    first_cam = catalog[0]
    assert "camera_id" in first_cam
    assert "latitude" in first_cam
    assert "longitude" in first_cam
    assert "rtsp_url" in first_cam

def test_yolov9_detector_synthetic_frame():
    detector = YOLOv9Detector()
    # Create blank test frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    detections = detector.detect(frame)
    # Blank frame should have 0 detections without crashing
    assert isinstance(detections, list)

def test_video_processor_text_cleaning():
    processor = VideoProcessor()

    # Normalize dirty OCR plate text
    dirty_text = "gj-05 cd 1234!"
    cleaned = processor.clean_plate_text(dirty_text)
    assert cleaned == "GJ05CD1234"

    # Fix optical OCR confusion in state prefix (e.g. 0J -> GJ)
    fixed_text = processor.clean_plate_text("0J05AB9999")
    assert fixed_text.startswith("G")

@pytest.mark.asyncio
async def test_video_processor_frame_handling():
    processor = VideoProcessor()
    test_frame = np.full((544, 960, 3), 128, dtype=np.uint8)
    results = await processor.process_frame(test_frame, camera_id="cam01", pts_ms=10500)
    assert isinstance(results, list)
