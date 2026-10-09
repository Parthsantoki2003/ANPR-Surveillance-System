import json
import sys
from pathlib import Path

backend_dir = str(Path(__file__).resolve().parent.parent)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from utils import video_streamer


def test_capture_list_shows_verified_plate_from_sidecar(tmp_path, monkeypatch):
    camera_folder = tmp_path / "cam01"
    camera_folder.mkdir()
    image_name = "20261009_191040_242_SUVCROSSOVER_CAPTURED_conf85.jpg"
    (camera_folder / image_name).write_bytes(b"capture")
    (camera_folder / f"{image_name}.json").write_text(
        json.dumps({"plate_number": "AV-08 HVF"}), encoding="utf-8"
    )

    monkeypatch.setattr(video_streamer, "CAPTURED_VEHICLES_ROOT", str(tmp_path))
    monkeypatch.setattr(video_streamer, "init_captured_vehicles_folders", lambda: str(tmp_path))
    video_streamer._CAPTURES_CACHE.clear()

    result = video_streamer.list_captured_vehicle_frames("cam01", source="live")

    assert result["captures"][0]["plate_number"] == "AV08HVF"


def test_capture_filename_plate_takes_precedence_over_sidecar():
    assert video_streamer._capture_plate_number(
        "20261009_191040_242_SUVCROSSOVER_PLATE_EY61NBG_conf78.jpg",
        {"plate_number": "AV08HVF"},
    ) == "EY61NBG"
