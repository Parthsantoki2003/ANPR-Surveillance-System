"""Optional inference smoke tests for locally exported ONNX detector assets."""

from pathlib import Path

import pytest

from backend.utils.anpr_onnx import OnnxYolo

ROOT = Path(__file__).resolve().parents[1]


def test_exported_models_run_with_cuda_execution_provider() -> None:
    """Run real batch-one vehicle and plate graphs on the bundled sample frame."""
    torch = pytest.importorskip("torch")
    import onnxruntime as ort

    if (
        not torch.cuda.is_available()
        or "CUDAExecutionProvider" not in ort.get_available_providers()
    ):
        pytest.skip("CUDA execution provider unavailable")
    vehicle_onnx = ROOT / "backend" / "assets" / "yolov8n.onnx"
    plate_onnx = ROOT / "backend" / "assets" / "license_plate_detector.onnx"
    vehicle_weights = ROOT / "yolov8n.pt"
    plate_weights = ROOT / "backend" / "assets" / "license_plate_detector.pt"
    for artifact in (vehicle_onnx, plate_onnx, vehicle_weights, plate_weights):
        if not artifact.is_file():
            pytest.skip(f"required local model artifact unavailable: {artifact.name}")
    import cv2

    capture = cv2.VideoCapture(
        str(ROOT / "backend" / "assets" / "intersection_trimmed.mp4")
    )
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        pytest.skip("bundled ANPR smoke video unavailable")

    vehicle = OnnxYolo(vehicle_onnx, vehicle_weights, 640, 80, 1200 * 1024**2)
    plate = OnnxYolo(plate_onnx, plate_weights, 320, 1, 400 * 1024**2)
    try:
        detections = vehicle.predict(
            frame, imgsz=640, conf=0.1, iou=0.45, classes=[2, 3, 5, 7], max_det=100
        )[0].boxes
        assert len(detections) > 0
        assert all(int(item.cls[0]) in {2, 3, 5, 7} for item in detections)
        x1, y1, x2, y2 = map(int, detections[0].xyxy[0])
        crop = frame[max(0, y1) : y2, max(0, x1) : x2]
        if crop.size:
            localized = plate.predict(crop, imgsz=320, conf=0.05, iou=0.45, max_det=8)[
                0
            ].boxes
            assert all(int(item.cls[0]) == 0 for item in localized)
    finally:
        for model in (vehicle, plate):
            model.binding = model.input_value = model.output_value = model.session = (
                None
            )
        del vehicle, plate
        torch.cuda.empty_cache()
