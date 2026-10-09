import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

backend_dir = str(Path(__file__).resolve().parent.parent)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from utils import video_streamer


def _worker(*, last_frame_age=None, last_frame_is_live=True, active_consumers=1, started_age=20):
    now = time.time()
    return SimpleNamespace(
        lock=threading.Lock(),
        started_at=now - started_age,
        last_frame_at=now - last_frame_age if last_frame_age is not None else None,
        last_frame_is_live=last_frame_is_live if last_frame_age is not None else None,
        active_consumers=active_consumers,
        frame_seq=12,
    )


def _install_health_state(monkeypatch, workers):
    hub = SimpleNamespace(_lock=threading.Lock(), workers=workers)
    monkeypatch.setattr(video_streamer, "get_camera_stream_hub", lambda: hub)
    monkeypatch.setattr(video_streamer, "get_feed_control_status", lambda: {
        "stopped": False,
        "paused_cameras": [],
        "single_feed_mode": False,
        "single_camera_id": None,
    })


def test_camera_stream_health_requires_recent_live_frames(monkeypatch):
    _install_health_state(monkeypatch, {
        "live": _worker(last_frame_age=2),
        "custom": _worker(last_frame_age=2, last_frame_is_live=False),
        "offline": _worker(last_frame_age=20),
        "idle": _worker(last_frame_age=20, active_consumers=0),
        "connecting": _worker(last_frame_age=None, started_age=3),
    })

    health = video_streamer.get_camera_stream_health()

    assert health["live"]["status"] == "Online"
    assert health["custom"]["status"] == "Custom Feed"
    assert health["offline"]["status"] == "Offline"
    assert health["idle"]["status"] == "Idle"
    assert health["connecting"]["status"] == "Connecting"


def test_pause_controls_override_recent_stream_frames(monkeypatch):
    _install_health_state(monkeypatch, {"cam01": _worker(last_frame_age=1)})
    monkeypatch.setattr(video_streamer, "get_feed_control_status", lambda: {
        "stopped": False,
        "paused_cameras": ["cam01"],
        "single_feed_mode": False,
        "single_camera_id": None,
    })

    assert video_streamer.get_camera_stream_health()["cam01"]["status"] == "Paused"


def test_browser_frames_are_included_in_camera_health(monkeypatch):
    _install_health_state(monkeypatch, {})
    monkeypatch.setattr(video_streamer, "_ANPR_BROWSER_LAST_SEEN", {
        "browser-live": time.monotonic() - 1,
        "browser-custom": time.monotonic() - 1,
    })
    monkeypatch.setattr(video_streamer, "_ANPR_BROWSER_SOURCE_IS_CUSTOM", {
        "browser-live": False,
        "browser-custom": True,
    })

    health = video_streamer.get_camera_stream_health()

    assert health["browser-live"]["status"] == "Online"
    assert health["browser-custom"]["status"] == "Custom Feed"
    assert health["browser-custom"]["source"] == "custom"
