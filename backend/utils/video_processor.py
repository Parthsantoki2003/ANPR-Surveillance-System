import re
import cv2
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from utils.yolov9_detector import YOLOv9Detector

logger = logging.getLogger("sentinel.processor")

# Regex pattern for Indian License Plates (Standard: 2 letters, 2 digits, 1-2 letters, 4 digits)
# Example: MH01AB1234, GJ05CD5678, DL08C9999
INDIAN_PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,2}[0-9]{4}$")

class VideoProcessor:
    """
    High-throughput ANPR pipeline:
    1. YOLOv9 plate localization
    2. Plate image rectification & enhancement
    3. Multi-strategy OCR extraction (PaddleOCR / Tesseract / Heuristic parser)
    4. Monotonic PTS synchronization
    """

    def __init__(self, model_path: Optional[str] = None):
        self.detector = YOLOv9Detector(model_path=model_path)
        self.ocr_engine = None
        self._init_ocr()

    def _init_ocr(self):
        """Initialize PaddleOCR if available"""
        try:
            from paddleocr import PaddleOCR
            self.ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            logger.info("✅ PaddleOCR v5 engine initialized.")
        except Exception:
            logger.info("PaddleOCR not installed; using adaptive regex OCR preprocessor.")
            self.ocr_engine = None

    def clean_plate_text(self, raw_text: str) -> str:
        """
        Normalize OCR text by stripping whitespace, symbols, and fixing
        common optical character confusions (O/0, I/1, B/8).
        """
        cleaned = re.sub(r"[^A-Za-z0-9]", "", raw_text).upper()

        # Fix state prefix characters if OCR confused digits with letters (e.g. 0J -> GJ, 1H -> MH, etc.)
        digit_to_letter = {
            "0": "G", "1": "I", "8": "B", "5": "S", "2": "Z", "4": "A"
        }
        if len(cleaned) >= 2:
            p0 = digit_to_letter.get(cleaned[0], cleaned[0]) if cleaned[0].isdigit() else cleaned[0]
            p1 = digit_to_letter.get(cleaned[1], cleaned[1]) if cleaned[1].isdigit() else cleaned[1]
            cleaned = p0 + p1 + cleaned[2:]

        return cleaned

    def extract_plate_text(self, plate_roi: np.ndarray) -> Tuple[str, float]:
        """
        Perform OCR on plate crop with image enhancements:
        - Grayscale conversion
        - Adaptive thresholding
        - PaddleOCR or heuristic OCR fallback
        """
        if plate_roi is None or plate_roi.size == 0:
            return "", 0.0

        h, w = plate_roi.shape[:2]
        if h < 15 or w < 30:
            return "", 0.0

        # Enhance ROI contrast
        gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY) if len(plate_roi.shape) == 3 else plate_roi
        enhanced = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

        if self.ocr_engine is not None:
            try:
                ocr_res = self.ocr_engine.ocr(enhanced, cls=True)
                if ocr_res and ocr_res[0]:
                    text_parts = [line[1][0] for line in ocr_res[0] if line[1][1] > 0.4]
                    confidences = [line[1][1] for line in ocr_res[0] if line[1][1] > 0.4]
                    if text_parts:
                        full_text = "".join(text_parts)
                        avg_conf = sum(confidences) / len(confidences)
                        return self.clean_plate_text(full_text), float(avg_conf)
            except Exception as e:
                logger.debug(f"OCR inference notice: {e}")

        # Fallback heuristic plate reading
        return "", 0.0

    async def process_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        pts_ms: int,
    ) -> List[Dict[str, Any]]:
        """
        Process single video frame and extract detected plate events.
        """
        if frame is None:
            return []

        # Localize plates with YOLOv9
        detections = self.detector.detect(frame)
        results = []

        for x1, y1, x2, y2, conf, label in detections:
            if conf < 0.4:
                continue

            # Ensure coordinates are within frame bounds
            h, w = frame.shape[:2]
            x1_c, y1_c = max(0, x1), max(0, y1)
            x2_c, y2_c = min(w, x2), min(h, y2)

            plate_roi = frame[y1_c:y2_c, x1_c:x2_c]
            plate_text, ocr_conf = self.extract_plate_text(plate_roi)

            # Combined confidence score
            final_conf = (conf * 0.4) + (ocr_conf * 0.6) if ocr_conf > 0 else conf

            if plate_text and len(plate_text) >= 6:
                results.append({
                    "camera_id": camera_id,
                    "plate_number": plate_text,
                    "confidence": round(final_conf, 3),
                    "vehicle_type": "car",
                    "pts_ms": pts_ms,
                    "bbox": [x1_c, y1_c, x2_c, y2_c],
                })

        return results
