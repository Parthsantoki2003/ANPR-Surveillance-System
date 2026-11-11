"""End-to-end service integration using the real CPU ByteTrack implementation."""

import time

import cv2
import numpy as np
import pytest

from backend.utils import video_streamer as streamer
from backend.utils.anpr_runtime import ThermalThrottle


class _Box:
    def __init__(
        self, box: tuple[int, int, int, int], score: float, label: int
    ) -> None:
        self.xyxy = np.asarray([box], dtype=np.float32)
        self.conf = np.asarray([score], dtype=np.float32)
        self.cls = np.asarray([label], dtype=np.float32)


class _Result:
    def __init__(self, boxes: list[_Box]) -> None:
        self.boxes = boxes


@pytest.mark.parametrize(
    "mode,cloud_text,expected_reader,expected_cloud_calls",
    [
        ("hybrid", "MH12AB1234", "gemini", 1),
        ("hybrid", "", "Local OCR", 1),
        ("local", "", "Local OCR", 0),
    ],
)
def test_browser_detection_preserves_local_cloud_policy(
    monkeypatch,
    mode: str,
    cloud_text: str,
    expected_reader: str,
    expected_cloud_calls: int,
) -> None:
    """Keep API tracks and verify hybrid cloud/local fallback and local-only mode."""
    from backend.utils.anpr_runtime import BoundedExecutor

    frame = np.random.default_rng(55).integers(0, 256, (40, 160, 3), dtype=np.uint8)
    encoded, jpg = cv2.imencode(".jpg", frame)
    assert encoded
    vehicles, plates = object(), object()
    detections = _Result([_Box((0, 0, 160, 40), 0.95, 2)])
    localized = _Result([_Box((20, 20, 140, 40), 0.95, 0)])
    monkeypatch.setattr(streamer, "_ANPR_MAX_DETECTIONS", 100)
    monkeypatch.setenv("ANPR_CUSTOM_IMGSZ", "960")
    monkeypatch.setattr(streamer, "_ANPR_QUALITY_ENABLED", True)
    monkeypatch.setattr(streamer, "_ANPR_THERMAL", ThermalThrottle(enabled=False))
    monkeypatch.setattr(streamer, "get_anpr_engine_mode", lambda: mode)
    monkeypatch.setattr(streamer, "get_anpr_vision_provider", lambda: "gemini")
    monkeypatch.setattr(streamer, "get_anpr_llm_quality_filter", lambda: True)
    monkeypatch.setattr(streamer, "get_vehicle_model", lambda: vehicles)
    monkeypatch.setattr(streamer, "get_plate_model", lambda: plates)
    vehicle_predict_settings = []

    def predict(model, *args, **kwargs):
        if model is vehicles:
            vehicle_predict_settings.append(kwargs)
            return detections
        return localized

    monkeypatch.setattr(streamer, "_predict_anpr", predict)
    cloud_calls: list[int] = []
    local_calls: list[int] = []

    def cloud_reader(*args, **kwargs):
        cloud_calls.append(1)
        return cloud_text, 0.96 if cloud_text else 0.0

    def local_reader(candidates, **kwargs):
        local_calls.append(1)
        return "MH12AB1234", 0.94, candidates[0][0]

    monkeypatch.setattr(streamer, "_extract_plate_via_gemini_vision", cloud_reader)
    monkeypatch.setattr(streamer, "_extract_plate_via_local_ai_ensemble", local_reader)
    monkeypatch.setattr(streamer, "get_gemini_api_key", lambda: "configured")
    monkeypatch.setattr(streamer, "get_groq_api_key", lambda: "")
    monkeypatch.setattr(streamer, "get_openai_api_key", lambda: "")
    published: list[dict] = []
    monkeypatch.setattr(streamer, "_publish_anpr_read", published.append)
    monkeypatch.setattr(streamer, "_save_vehicle_capture_to_camera_folder", lambda **kwargs: None)
    monkeypatch.setattr(
        streamer,
        "_record_temporal_plate_vote",
        lambda *args, **kwargs: (args[3], args[4]),
    )
    monkeypatch.setattr(streamer, "_clear_latest_vision_metadata", lambda: None)
    monkeypatch.setattr(streamer, "_take_latest_vision_metadata", lambda: {})

    pool = BoundedExecutor(max_workers=1, max_queue=2)
    monkeypatch.setattr(streamer, "_OCR_EXECUTOR", pool)
    coordinator = streamer.ReadCoordinator(
        pool,
        streamer._recognize_anpr_read,
        streamer._publish_anpr_read,
        settle_seconds=0.0,
        autostart=True,
    )
    monkeypatch.setattr(streamer, "_ANPR_COORDINATOR", coordinator)
    try:
        latest = []
        for _ in range(6):
            latest = streamer.detect_vehicles_on_frame_bytes(
                "test-camera", jpg.tobytes(), is_custom_source=True
            )
            assert len(latest) == 1
            assert latest[0]["vehicle_type"] == "sedan"
            time.sleep(0.04)
        assert vehicle_predict_settings
        assert all(call["imgsz"] == 640 for call in vehicle_predict_settings)
        assert all(call["agnostic_nms"] for call in vehicle_predict_settings)
        deadline = time.monotonic() + 3
        while not published and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(published) == 1
        assert published[0]["track_id"] == latest[0]["track_id"]
        assert published[0]["text"] == "MH12AB1234"
        assert published[0]["reader"] == expected_reader
        assert published[0]["reason"] == "stable"
        assert len(cloud_calls) == expected_cloud_calls
        assert len(local_calls) == (0 if cloud_text else 1)
        status = streamer.get_anpr_runtime_status()
        assert status["ocr_pending"] == 0
        assert status["retained_crop_bytes"] == 0
    finally:
        coordinator.shutdown(wait=True)
        pool.shutdown(wait=True)
        streamer.reset_camera_anpr("test-camera")


def test_center_roi_limits_ocr_without_hiding_vehicle_tracks(monkeypatch) -> None:
    from types import SimpleNamespace

    from backend.utils import video_streamer as streamer

    camera_id = "center-roi-test"
    observed = [
        {
            "track_id": 11, "bbox": (80, 35, 120, 90), "class_id": 2,
            "confidence": 0.9, "consecutive": 2, "tentative": False,
        },
        {
            "track_id": 12, "bbox": (0, 35, 40, 90), "class_id": 2,
            "confidence": 0.9, "consecutive": 2, "tentative": False,
        },
    ]
    submitted = []

    class Tracker:
        def update(self, *_args):
            return observed, set()

    class Coordinator:
        def observe(self, *_args):
            pass

        def submit(self, _camera, track_id, *_args):
            submitted.append(track_id)
            return True

    monkeypatch.setenv("ANPR_CENTER_ROI_CENTER", "0.5")
    monkeypatch.setenv("ANPR_CENTER_ROI_WIDTH", "0.2")
    monkeypatch.setattr(streamer, "is_camera_paused", lambda *_: False)
    monkeypatch.setattr(streamer, "_ANPR_TRACKERS", Tracker())
    monkeypatch.setattr(streamer, "_ANPR_THERMAL", ThermalThrottle(enabled=False))
    monkeypatch.setattr(streamer, "get_vehicle_model", lambda: object())
    monkeypatch.setattr(
        streamer, "_predict_anpr", lambda *_args, **_kwargs: SimpleNamespace(boxes=[])
    )
    monkeypatch.setattr(streamer, "_anpr_request_valid", lambda *_: True)
    monkeypatch.setattr(streamer, "_get_anpr_coordinator", lambda: Coordinator())
    monkeypatch.setitem(streamer._CAMERA_SORT_TRACKERS, camera_id, {})
    monkeypatch.setitem(streamer._LATEST_CAMERA_TRACKS, camera_id, [])

    tracks = streamer._detect_anpr_frame(
        camera_id, np.zeros((100, 200, 3), dtype=np.uint8), True, True
    )

    assert len(tracks) == 2
    assert submitted == [11]


def test_custom_high_res_upload_bypasses_center_lane_filter(monkeypatch) -> None:
    from backend.utils import video_streamer as streamer

    vehicle = np.random.default_rng(24).integers(0, 256, (120, 240, 3), dtype=np.uint8)
    encoded, jpg = cv2.imencode(".jpg", vehicle)
    assert encoded
    submitted = []

    class Coordinator:
        def submit(self, camera_id, track_id, crop, plate_crop, metadata, observation_id):
            submitted.append((crop.shape[:2], metadata["is_custom_source"], metadata["cx"]))
            return True

    monkeypatch.setenv("ANPR_CENTER_ROI_CENTER", "0.5")
    monkeypatch.setenv("ANPR_CENTER_ROI_WIDTH", "0.2")
    monkeypatch.setattr(streamer, "is_camera_paused", lambda *_: False)
    monkeypatch.setattr(streamer, "_anpr_request_valid", lambda *_: True)
    monkeypatch.setattr(streamer, "_get_anpr_coordinator", lambda: Coordinator())

    queued = streamer.queue_high_res_ocr_crop(
        "custom-edge-lane", jpg.tobytes(), 901, confidence=.9,
        norm_cx=.15, is_custom_source=True, observation_id="custom-edge-lane:901:1",
    )

    assert queued
    assert submitted == [((120, 240), True, .15)]


def test_capture_archives_best_vehicle_frame_before_ocr_admission(monkeypatch) -> None:
    """A no-read crop is archived even when later OCR processing fails."""
    from backend.utils import video_streamer as streamer

    vehicle = np.random.default_rng(31).integers(0, 256, (64, 160, 3), dtype=np.uint8)
    plate = vehicle[32:52, 32:128]
    ok_vehicle, encoded_vehicle = cv2.imencode(".jpg", vehicle)
    ok_plate, encoded_plate = cv2.imencode(".jpg", plate)
    assert ok_vehicle and ok_plate
    events: list[str] = []

    class Coordinator:
        def submit(self, camera_id, track_id, crop, plate_crop, metadata, observation_id):
            events.append("ocr_admitted")
            assert crop.shape == vehicle.shape
            assert plate_crop is not None and plate_crop.size
            return True

    monkeypatch.setenv("ANPR_CAPTURE_POLICY", "all")
    monkeypatch.setattr(streamer, "_ANPR_COORDINATOR", Coordinator())
    monkeypatch.setattr(
        streamer, "_save_vehicle_capture_to_camera_folder",
        lambda **kwargs: events.append("vehicle_archived"),
    )
    queued = streamer.queue_high_res_ocr_crop(
        "capture-test", encoded_vehicle.tobytes(), 123,
        confidence=0.9, observation_id="capture-test:123:frame1",
        raw_plate_jpeg_bytes=encoded_plate.tobytes(),
    )
    assert queued
    assert events == ["vehicle_archived", "ocr_admitted"]


def test_custom_feed_archives_before_ocr_with_live_policy_localized(monkeypatch) -> None:
    """Custom frames are archived even when live-feed policy requires plate localization."""
    vehicle = np.random.default_rng(42).integers(0, 256, (64, 160, 3), dtype=np.uint8)
    encoded, jpg = cv2.imencode(".jpg", vehicle)
    assert encoded
    events: list[str] = []

    class Coordinator:
        def submit(self, *args, **kwargs):
            events.append("ocr_admitted")
            return True

    monkeypatch.setenv("ANPR_CAPTURE_POLICY", "localized")
    monkeypatch.setenv("ANPR_CUSTOM_CAPTURE_POLICY", "all")
    monkeypatch.setattr(streamer, "_ANPR_COORDINATOR", Coordinator())
    monkeypatch.setattr(
        streamer, "_save_vehicle_capture_to_camera_folder",
        lambda **kwargs: events.append("vehicle_archived"),
    )
    queued = streamer.queue_high_res_ocr_crop(
        "custom-capture-test", jpg.tobytes(), 456,
        is_custom_source=True, observation_id="custom-capture-test:456:frame1",
    )
    assert queued
    assert events == ["vehicle_archived", "ocr_admitted"]


def test_detector_and_crop_routes_use_separate_bounded_pools() -> None:
    """The crop route cannot exhaust the detector route's bounded worker pool."""
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "backend" / "main.py"
    module = ast.parse(source.read_text(encoding="utf-8"))
    assignments = {
        node.targets[0].id: node.value
        for node in module.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    }
    detector = assignments["_DETECT_EXECUTOR"]
    crops = assignments["_OCR_CROP_EXECUTOR"]
    assert isinstance(detector, ast.Call) and isinstance(crops, ast.Call)
    assert detector.func.id == crops.func.id == "BoundedExecutor"
    assert ast.literal_eval(detector.keywords[0].value) == 8
    assert ast.literal_eval(detector.keywords[1].value) == 32
    assert ast.literal_eval(crops.keywords[0].value) == 8
    assert ast.literal_eval(crops.keywords[1].value) == 32
    routes = {
        node.name: node
        for node in module.body
        if isinstance(node, ast.AsyncFunctionDef)
    }

    def submitted_pool(function):
        return {
            node.func.value.id
            for node in ast.walk(routes[function])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "try_submit"
            and isinstance(node.func.value, ast.Name)
        }

    assert submitted_pool("camera_realtime_yolo_detect") == {"_DETECT_EXECUTOR"}
    assert submitted_pool("camera_high_resolution_ocr_crop") == {
        "_OCR_CROP_EXECUTOR"
    }


def test_ocr_candidate_ranking_prefers_plate_localizers_over_textured_context() -> None:
    """A sharp bumper/background crop must not outrank a localized plate box."""
    from backend.utils.video_streamer import _rank_anpr_candidates

    detector_low = (120.0, np.zeros((20, 64), np.uint8), {}, "detector", 0.4)
    detector_high = (100.0, np.ones((20, 64), np.uint8), {}, "detector", 0.8)
    cv2_candidate = (400.0, np.full((20, 64), 2, np.uint8), {}, "cv2", 0.0)
    browser = (1000.0, np.full((40, 100), 3, np.uint8), {}, "browser", 0.0)
    ranked = _rank_anpr_candidates(
        [browser, detector_low, cv2_candidate, detector_high]
    )
    assert [item[3] for item in ranked] == ["detector", "cv2", "browser"]
    assert ranked[0] is detector_high


def test_custom_feed_uses_visible_browser_plate_crop_first(monkeypatch) -> None:
    from backend.utils.video_streamer import _rank_anpr_candidates

    detector = (100.0, np.zeros((20, 80), np.uint8), {}, "detector", 0.8)
    browser = (80.0, np.ones((24, 96), np.uint8), {}, "browser", 0.0)
    cv2_candidate = (200.0, np.full((20, 70), 2, np.uint8), {}, "cv2", 0.0)
    monkeypatch.setenv(
        "ANPR_CUSTOM_PLATE_CROP_PRIORITY", "browser,detector,cv2"
    )

    ranked = _rank_anpr_candidates(
        [detector, cv2_candidate, browser], is_custom_source=True
    )

    assert [item[3] for item in ranked] == ["browser", "detector", "cv2"]
    assert _rank_anpr_candidates(
        [detector, cv2_candidate, browser], is_custom_source=False
    )[0] is detector


def test_local_ocr_receives_detector_roi_before_browser_context(monkeypatch) -> None:
    """Keep the plate-model ROI first in the existing local OCR fallback path."""
    from types import SimpleNamespace

    from backend.utils import video_streamer as streamer

    vehicle = np.random.default_rng(8).integers(0, 256, (80, 160, 3), dtype=np.uint8)
    browser = vehicle[40:70, 20:140]
    detections = SimpleNamespace(boxes=[
        _Box((20, 20, 80, 45), .8, 0),
        _Box((90, 25, 145, 48), .6, 0),
    ])
    received = []
    saved = []
    monkeypatch.setenv("ANPR_CAPTURE_POLICY", "localized")
    monkeypatch.setattr(streamer, "_save_vehicle_capture_to_camera_folder", lambda **kwargs: saved.append(kwargs))
    monkeypatch.setattr(streamer, "_is_cloud_ocr_candidate", lambda *args: (True, "qualified"))
    monkeypatch.setattr(streamer, "_anpr_request_valid", lambda *_: True)
    monkeypatch.setattr(streamer, "get_plate_model", lambda: object())
    monkeypatch.setattr(streamer, "_predict_anpr", lambda *args, **kwargs: detections)
    monkeypatch.setattr(streamer, "_anpr_quality", lambda crop: (True, {
        "reason": "accepted", "vol": 100.0, "hf_ratio": .3,
        "w": crop.shape[1], "h": crop.shape[0],
    }))
    monkeypatch.setenv("ANPR_PLATE_BOX_PAD_X", "0.5")
    monkeypatch.setenv("ANPR_PLATE_BOX_PAD_Y", "0.5")
    monkeypatch.setattr(streamer, "get_anpr_engine_mode", lambda: "local")

    def local_reader(candidates, **kwargs):
        received.extend(candidates)
        saved.append({"stage": "ocr_started"})
        return "MH12AB1234", .95, candidates[0][0]

    monkeypatch.setattr(streamer, "_extract_plate_via_local_ai_ensemble", local_reader)
    record = streamer._recognize_anpr_read({
        "camera_id": "roi-test", "track_id": 9, "metadata": {},
        "crop": vehicle, "plate_crop": browser,
        "observation_id": "roi-test:9:frame1",
    })
    assert record["text"] == "MH12AB1234"
    assert record["plate_source"] == "detector"
    assert len(received) == 2
    assert received[0][0].shape[:2] == (49, 110)
    assert received[1][0] is browser
    assert len(saved) == 2
    assert saved[0]["decoded_plate"] == ""
    assert saved[1]["stage"] == "ocr_started"


def test_custom_all_policy_archives_before_plate_localization(monkeypatch) -> None:
    from backend.utils import video_streamer as streamer

    vehicle = np.random.default_rng(22).integers(0, 256, (80, 160, 3), dtype=np.uint8)
    saved = []
    monkeypatch.setenv("ANPR_CUSTOM_CAPTURE_POLICY", "all")
    monkeypatch.setattr(streamer, "_save_vehicle_capture_to_camera_folder", lambda **kwargs: saved.append(kwargs))
    monkeypatch.setattr(streamer, "_anpr_request_valid", lambda *_: True)
    monkeypatch.setattr(streamer, "get_plate_model", lambda: None)
    monkeypatch.setattr(streamer, "localize_plate_subregion_cv2", lambda *_: [])

    result = streamer._recognize_anpr_read({
        "camera_id": "custom-all", "track_id": 4,
        "metadata": {"is_custom_source": True},
        "crop": vehicle, "plate_crop": None,
        "observation_id": "custom-all:4:frame1",
    })

    assert result["reason_detail"] == "quality_rejected"
    assert len(saved) == 1
    assert saved[0]["veh_crop"] is vehicle
    assert saved[0]["plate_crop"] is None


def test_plate_detector_zooms_lower_vehicle_when_full_crop_misses(monkeypatch) -> None:
    from types import SimpleNamespace

    from backend.utils import video_streamer as streamer

    vehicle = np.random.default_rng(23).integers(0, 256, (120, 240, 3), dtype=np.uint8)
    predictions = [SimpleNamespace(boxes=[]), _Result([_Box((30, 20, 100, 40), .8, 0)])]
    detector_inputs = []
    ocr_inputs = []

    def predict(_model, image, **kwargs):
        detector_inputs.append((image.copy(), kwargs))
        return predictions[len(detector_inputs) - 1]

    def local_reader(candidates, **kwargs):
        ocr_inputs.extend(image for image, _ in candidates)
        return "", 0.0, candidates[0][0]

    monkeypatch.setenv("ANPR_PLATE_IMGSZ", "640")
    monkeypatch.setenv("ANPR_PLATE_BOX_PAD_X", "0")
    monkeypatch.setenv("ANPR_PLATE_BOX_PAD_Y", "0")
    monkeypatch.setenv("ANPR_CAPTURE_POLICY", "read")
    monkeypatch.setattr(streamer, "_anpr_request_valid", lambda *_: True)
    monkeypatch.setattr(streamer, "get_plate_model", lambda: object())
    monkeypatch.setattr(streamer, "_predict_anpr", predict)
    monkeypatch.setattr(streamer, "localize_plate_subregion_cv2", lambda *_: [])
    monkeypatch.setattr(streamer, "_anpr_quality", lambda crop: (True, {
        "reason": "accepted", "vol": 100.0, "hf_ratio": .3,
        "w": crop.shape[1], "h": crop.shape[0],
    }))
    monkeypatch.setattr(streamer, "get_anpr_engine_mode", lambda: "local")
    monkeypatch.setattr(streamer, "_extract_plate_via_local_ai_ensemble", local_reader)
    monkeypatch.setattr(streamer, "_save_vehicle_capture_to_camera_folder", lambda **kwargs: None)

    streamer._recognize_anpr_read({
        "camera_id": "zoom-test", "track_id": 5, "metadata": {},
        "crop": vehicle, "plate_crop": None,
        "observation_id": "zoom-test:5:frame1",
    })

    assert len(detector_inputs) == 2
    assert detector_inputs[0][0] is not None
    assert detector_inputs[0][1]["imgsz"] == 640
    assert np.array_equal(detector_inputs[1][0], vehicle[40:, :])
    assert np.array_equal(ocr_inputs[0], vehicle[58:82, 27:103])


def test_localized_capture_policy_skips_unlocalized_unreadable_vehicle(monkeypatch) -> None:
    """A clear vehicle with no plate localization is not archived as a plate capture."""
    from types import SimpleNamespace

    from backend.utils import video_streamer as streamer

    vehicle = np.random.default_rng(21).integers(0, 256, (80, 160, 3), dtype=np.uint8)
    saved = []
    monkeypatch.setenv("ANPR_CAPTURE_POLICY", "localized")
    monkeypatch.setattr(streamer, "_save_vehicle_capture_to_camera_folder", lambda **kwargs: saved.append(kwargs))
    monkeypatch.setattr(streamer, "_anpr_request_valid", lambda *_: True)
    monkeypatch.setattr(streamer, "get_plate_model", lambda: object())
    monkeypatch.setattr(
        streamer, "_predict_anpr", lambda *args, **kwargs: SimpleNamespace(boxes=[])
    )
    monkeypatch.setattr(streamer, "localize_plate_subregion_cv2", lambda *_: [])
    monkeypatch.setattr(streamer, "_anpr_quality", lambda crop: (True, {
        "reason": "accepted", "vol": 100.0, "hf_ratio": .3,
        "w": crop.shape[1], "h": crop.shape[0],
    }))
    monkeypatch.setattr(streamer, "get_anpr_engine_mode", lambda: "local")
    monkeypatch.setattr(
        streamer, "_extract_plate_via_local_ai_ensemble",
        lambda candidates, **kwargs: ("", 0.0, candidates[0][0]),
    )
    result = streamer._recognize_anpr_read({
        "camera_id": "localized-only", "track_id": 4, "metadata": {},
        "crop": vehicle, "plate_crop": vehicle[40:70, 20:140],
        "observation_id": "localized-only:4:frame1",
    })
    assert result["text"] == ""
    assert not saved


def test_ocr_lifecycle_settings_are_read_from_environment(monkeypatch) -> None:
    """Temporal/retry controls can be tuned without changing Python source."""
    from backend.utils import video_streamer as streamer

    captured = {}

    class Coordinator:
        def __init__(self, executor, process, publish, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(streamer, "ReadCoordinator", Coordinator)
    monkeypatch.setattr(streamer, "_ANPR_COORDINATOR", None)
    monkeypatch.setenv("ANPR_OCR_STABLE_FRAMES", "7")
    monkeypatch.setenv("ANPR_OCR_FINAL_CONFIDENCE", "0.72")
    monkeypatch.setenv("ANPR_OCR_MAX_ATTEMPTS", "4")
    monkeypatch.setenv("ANPR_OCR_RETRY_GAP_SECONDS", "2.5")
    monkeypatch.setenv("ANPR_OCR_RETRY_SHARPNESS_GAIN", "1.05")
    streamer._get_anpr_coordinator()
    assert captured["stable_frames"] == 7
    assert captured["final_confidence"] == .72
    assert captured["max_attempts"] == 4
    assert captured["retry_gap_seconds"] == 2.5
    assert captured["sharpness_gain"] == 1.05


def test_cloud_fallback_list_is_explicit_and_ordered(monkeypatch) -> None:
    """Use one selected cloud provider unless fallback providers are configured."""
    from backend.utils import video_streamer as streamer

    monkeypatch.setattr(streamer, "get_anpr_vision_provider", lambda: "groq")
    monkeypatch.setenv("ANPR_CLOUD_FALLBACK_PROVIDERS", "")
    assert streamer._cloud_provider_order() == ("groq",)
    monkeypatch.setenv(
        "ANPR_CLOUD_FALLBACK_PROVIDERS", "gemini,gpt,groq,invalid,gemini"
    )
    assert streamer._cloud_provider_order() == ("groq", "gemini", "gpt")


def test_temporal_minimum_confidence_is_configurable(monkeypatch) -> None:
    """A deliberate lower confidence floor is applied to temporal vote intake."""
    from backend.utils import video_streamer as streamer

    monkeypatch.setenv("ANPR_OCR_MIN_CONFIDENCE", "0.4")
    plate, confidence = streamer._record_temporal_plate_vote(
        "confidence-test", .5, .5, "ZZ99ZZZ", .45,
        observation_id="confidence-test:1", track_id=987654, allow_single=True,
    )
    assert plate == "ZZ99ZZZ"
    assert confidence == .45


def test_local_ocr_variant_count_is_configurable(monkeypatch) -> None:
    """Optional image variants are bounded and off by default."""
    from backend.utils import video_streamer as streamer

    crop = np.random.default_rng(7).integers(0, 256, (24, 96, 3), dtype=np.uint8)
    variants = [np.zeros((64, 160), np.uint8) + index for index in range(1, 4)]
    seen = []

    class Reader:
        def run(self, image, return_confidence=True):
            seen.append(image.shape)
            return []

    monkeypatch.setattr(streamer, "get_fast_plate_ocr_model", lambda: Reader())
    monkeypatch.setattr(streamer, "get_rapid_ocr_model", lambda: None)
    monkeypatch.setattr(streamer, "_anpr_quality", lambda image: (True, {}))
    monkeypatch.setattr(
        streamer, "enhance_plate_low_quality_variants", lambda image: variants
    )
    monkeypatch.setenv("ANPR_OCR_VARIANT_COUNT", "2")
    streamer._extract_plate_via_local_ai_ensemble([(crop, True)])
    assert seen == [crop.shape, variants[0].shape, variants[1].shape]
    seen.clear()
    monkeypatch.setenv("ANPR_OCR_VARIANT_COUNT", "0")
    streamer._extract_plate_via_local_ai_ensemble([(crop, True)])
    assert seen == [crop.shape]


def test_grid_plate_gate_accepts_native_64_by_16_crop(monkeypatch) -> None:
    """The recall profile accepts native-size crops, not artificial upscales."""
    from backend.utils import video_streamer as streamer

    monkeypatch.setenv("ANPR_MIN_PLATE_WIDTH", "64")
    monkeypatch.setenv("ANPR_MIN_PLATE_HEIGHT", "16")
    crop = np.random.default_rng(19).integers(0, 256, (16, 64, 3), dtype=np.uint8)
    accepted, details = streamer._anpr_quality(crop)
    assert accepted, details
    assert (details["w"], details["h"]) == (64, 16)
    too_small, details = streamer._anpr_quality(crop[:, :-1])
    assert not too_small
    assert details["reason"] == "too_small"


def test_cuda_oom_retries_detector_on_cpu(monkeypatch) -> None:
    """A CUDA allocation failure switches inference to CPU once, not a hot loop."""
    import torch

    from backend.utils import video_streamer as streamer

    calls: list[dict] = []

    class Model:
        def predict(self, image: np.ndarray, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError("CUDA out of memory")
            return ["cpu-retry-result"]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(streamer, "_ANPR_CPU_FALLBACK", False)
    monkeypatch.setattr(
        streamer,
        "_activate_anpr_cpu_fallback",
        lambda: setattr(streamer, "_ANPR_CPU_FALLBACK", True),
    )
    result = streamer._predict_anpr(
        Model(), np.zeros((20, 80, 3), np.uint8), imgsz=640, conf=0.1
    )
    assert result == "cpu-retry-result"
    assert [call["device"] for call in calls] == [0, "cpu"]
    assert [call["quantize"] for call in calls] == [16, 32]
    assert streamer._ANPR_CPU_FALLBACK


def test_plate_sanitizer_repairs_common_indian_and_uk_ocr_swaps() -> None:
    from backend.utils.video_streamer import sanitize_indian_plate

    assert sanitize_indian_plate("6J2SAA43AS") == "GJ25AA4345"
    assert sanitize_indian_plate("4P0SJEQ") == "AP05JEO"
    assert sanitize_indian_plate("ABC1234") == "ABC1234"


def test_detector_gap_keeps_active_track_visible_briefly(monkeypatch) -> None:
    from types import SimpleNamespace

    from backend.utils import video_streamer as streamer

    camera_id = "detector-gap-test"

    class Tracker:
        def update(self, *_args):
            return [], set()

        def active_ids(self, _camera_id):
            return {91}

    class Coordinator:
        def observe(self, *_args):
            pass

    monkeypatch.setenv("ANPR_TRACK_DISPLAY_GRACE_SECONDS", "0.5")
    monkeypatch.setattr(streamer, "is_camera_paused", lambda *_: False)
    monkeypatch.setattr(streamer, "_ANPR_TRACKERS", Tracker())
    monkeypatch.setattr(streamer, "_ANPR_THERMAL", ThermalThrottle(enabled=False))
    monkeypatch.setattr(streamer, "get_vehicle_model", lambda: object())
    monkeypatch.setattr(
        streamer, "_predict_anpr", lambda *_args, **_kwargs: SimpleNamespace(boxes=[])
    )
    monkeypatch.setattr(streamer, "_anpr_request_valid", lambda *_: True)
    monkeypatch.setattr(streamer, "_get_anpr_coordinator", lambda: Coordinator())
    monkeypatch.setitem(
        streamer._CAMERA_SORT_TRACKERS,
        camera_id,
        {
            91: {
                "track_id": 91,
                "x1": 0.2,
                "y1": 0.3,
                "x2": 0.6,
                "y2": 0.8,
                "cx": 0.4,
                "cy": 0.55,
                "vx": 0.01,
                "vy": 0.0,
                "style": "CAR",
                "vehicle_type": "sedan",
                "color": "#00FF00",
                "conf": 0.9,
                "best_plate": "GJ25AA4345",
                "best_score": 0.9,
                "is_threat": False,
                "last_ts": time.time(),
            }
        },
    )
    monkeypatch.setitem(streamer._LATEST_CAMERA_TRACKS, camera_id, [])

    tracks = streamer._detect_anpr_frame(
        camera_id, np.zeros((100, 200, 3), dtype=np.uint8), False, False
    )

    assert len(tracks) == 1
    assert tracks[0]["track_id"] == 91
    assert tracks[0]["plate_text"] == "GJ25AA4345"
    assert not tracks[0]["motion_stable"]


def test_live_capture_policy_archives_every_admitted_vehicle_by_default(monkeypatch) -> None:
    monkeypatch.delenv("ANPR_CAPTURE_POLICY", raising=False)
    assert streamer._anpr_capture_policy(is_custom_source=False) == "all"


def test_raw_stream_tracking_avoids_unrequested_second_jpeg_encode() -> None:
    import threading

    worker = streamer.CameraCaptureWorker.__new__(streamer.CameraCaptureWorker)
    worker.lock = threading.Lock()
    worker.active_consumers = 0
    worker.raw_consumers = 0
    worker.last_consumer_time = 0.0

    worker.add_consumer()
    assert (worker.active_consumers, worker.raw_consumers) == (1, 0)
    worker.add_consumer(overlay=False)
    assert (worker.active_consumers, worker.raw_consumers) == (2, 1)
    worker.remove_consumer(overlay=False)
    worker.remove_consumer()
    assert (worker.active_consumers, worker.raw_consumers) == (0, 0)


def test_full_inference_queue_replaces_stale_frame_without_blocking() -> None:
    import queue

    worker = streamer.CameraCaptureWorker.__new__(streamer.CameraCaptureWorker)
    worker.camera_id = "queue-test"
    worker.source_generation = 3
    worker.inference_frames = queue.Queue(maxsize=1)
    worker.inference_frames.put((np.zeros((2, 2, 3), dtype=np.uint8), False, 2))

    frame = np.full((2, 2, 3), 17, dtype=np.uint8)
    worker._queue_inference_frame(frame, is_live=False)

    queued_frame, is_live, generation = worker.inference_frames.get_nowait()
    assert np.array_equal(queued_frame, frame)
    assert not is_live
    assert generation == 3


def test_detected_vehicle_is_archived_without_waiting_for_ocr(monkeypatch) -> None:
    class ImmediateCaptureExecutor:
        def try_submit(self, fn):
            fn()
            return object()

    saved = []
    metadata = {
        "vehicle_type": "car",
        "display_style": "CAR",
        "confidence": 0.9,
        "cx": 0.5,
        "cy": 0.5,
        "is_custom_source": False,
        "pause_epoch": streamer._PAUSE_EPOCH,
        "cam_pause_epoch": 0,
    }
    monkeypatch.setenv("ANPR_CAPTURE_POLICY", "all")
    monkeypatch.setattr(streamer, "_CAPTURE_EXECUTOR", ImmediateCaptureExecutor())
    monkeypatch.setattr(streamer, "_anpr_request_valid", lambda *_: True)
    monkeypatch.setattr(
        streamer,
        "_save_anpr_capture",
        lambda job, plate_crop: saved.append((job, plate_crop)),
    )
    streamer._CAPTURE_ARCHIVE_PENDING.clear()
    streamer._CAPTURE_ARCHIVE_LAST_SAVED.clear()

    streamer._archive_detected_vehicle(
        "archive-test", 42, np.ones((20, 40, 3), dtype=np.uint8), metadata
    )

    assert len(saved) == 1
    assert saved[0][0]["track_id"] == 42
    assert saved[0][1] is None


def test_all_capture_policy_saves_read_plate_before_tracker_finalization(monkeypatch) -> None:
    vehicle = np.full((80, 180, 3), 200, dtype=np.uint8)
    plate_crop = vehicle[42:62, 30:150]
    saved = []
    job = {
        "camera_id": "plate-upgrade-test",
        "track_id": 7,
        "crop": vehicle,
        "plate_crop": None,
        "metadata": {
            "is_custom_source": False,
            "pause_epoch": streamer._PAUSE_EPOCH,
            "cam_pause_epoch": 0,
            "cx": 0.5,
            "cy": 0.5,
        },
        "observation_id": "plate-upgrade-test:7:1",
    }

    monkeypatch.setenv("ANPR_CAPTURE_POLICY", "all")
    monkeypatch.setattr(streamer, "_anpr_request_valid", lambda *_: True)
    monkeypatch.setattr(streamer, "get_plate_model", lambda: None)
    monkeypatch.setattr(streamer, "localize_plate_subregion_cv2", lambda *_: [plate_crop])
    monkeypatch.setattr(
        streamer,
        "_anpr_quality",
        lambda *_: (True, {"vol": 180.0, "hf_ratio": 0.5}),
    )
    monkeypatch.setattr(streamer, "get_anpr_engine_mode", lambda: "local")
    monkeypatch.setattr(
        streamer,
        "_extract_plate_via_local_ai_ensemble",
        lambda *_args, **_kwargs: ("GJ25AA4345", 0.95, plate_crop),
    )
    monkeypatch.setattr(
        streamer,
        "_save_anpr_capture",
        lambda *args: saved.append(args),
    )

    result = streamer._recognize_anpr_read(job)

    assert result["text"] == "GJ25AA4345"
    assert [call[2] for call in saved if len(call) > 2] == ["GJ25AA4345"]
