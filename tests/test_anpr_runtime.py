"""Deterministic CPU-only tests for ANPR runtime admission controls."""

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.utils import anpr_runtime as runtime
from backend.utils.anpr_runtime import BoundedExecutor, ThermalThrottle, quality_gate


@pytest.fixture
def sharp_crop():
    return np.random.default_rng(42).integers(0, 256, (32, 96), dtype=np.uint8)


@pytest.mark.parametrize("channels", [None, 3, 4])
def test_quality_native_formats_and_original_magnitude_formula(sharp_crop, channels):
    crop = (
        sharp_crop
        if channels is None
        else np.repeat(sharp_crop[..., None], channels, axis=2)
    )
    original = crop.copy()
    accepted, info = quality_gate(crop)
    assert accepted
    assert info.keys() == {"reason", "vol", "hf_ratio", "w", "h"}
    assert info["reason"] == "accepted"
    assert (info["w"], info["h"]) == (96, 32)
    assert info["vol"] == pytest.approx(cv2.Laplacian(sharp_crop, cv2.CV_64F).var())
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(sharp_crop)))
    mask = np.zeros(sharp_crop.shape, dtype=np.uint8)
    cv2.circle(mask, (48, 16), int(0.2 * 32), 1, thickness=-1)
    ratio = spectrum[mask == 0].sum() / spectrum.sum()
    assert info["hf_ratio"] == pytest.approx(ratio)
    power_ratio = (spectrum[mask == 0] ** 2).sum() / (spectrum**2).sum()
    assert abs(ratio - power_ratio) > 0.1
    np.testing.assert_array_equal(crop, original)


@pytest.mark.parametrize("shape", [(20, 80), (21, 81)])
def test_quality_inclusive_size_and_metric_boundaries(shape):
    crop = np.random.default_rng(8).integers(0, 256, shape, dtype=np.uint8)
    _, info = quality_gate(crop, vol_thresh=0, fft_thresh=0)
    assert quality_gate(crop, vol_thresh=info["vol"], fft_thresh=info["hf_ratio"])[0]
    accepted, rejected = quality_gate(
        crop, vol_thresh=np.nextafter(info["vol"], np.inf), fft_thresh=0
    )
    assert not accepted and rejected["reason"] == "blurry_vol"
    accepted, rejected = quality_gate(
        crop, vol_thresh=0, fft_thresh=np.nextafter(info["hf_ratio"], np.inf)
    )
    assert not accepted and rejected["reason"] == "blurry_fft"


@pytest.mark.parametrize("shape", [(19, 80), (20, 79)])
def test_quality_rejects_small_without_upscaling(shape, monkeypatch):
    monkeypatch.setattr(
        cv2, "resize", Mock(side_effect=AssertionError("must not resize"))
    )
    accepted, info = quality_gate(np.zeros(shape, np.uint8))
    assert not accepted and info["reason"] == "too_small"
    assert (info["h"], info["w"]) == shape
    assert info["vol"] is None and info["hf_ratio"] is None


@pytest.mark.parametrize(
    "crop",
    [
        None,
        [],
        np.array(0, dtype=np.uint8),
        np.zeros((0, 80), np.uint8),
        np.zeros((20, 0), np.uint8),
        np.zeros((20, 80), np.float32),
        np.zeros((20, 80), np.uint16),
        np.zeros((20, 80, 1), np.uint8),
        np.zeros((20, 80, 2), np.uint8),
        np.zeros((20, 80, 5), np.uint8),
        np.zeros((1, 20, 80, 3), np.uint8),
    ],
)
@pytest.mark.parametrize("enabled", [True, False])
def test_quality_invalid_crops_rejected_even_when_disabled(crop, enabled):
    accepted, info = quality_gate(crop, enabled=enabled)
    assert not accepted and info["reason"] == "invalid_crop"
    assert info["vol"] is None and info["hf_ratio"] is None


def test_quality_disabled_skips_metrics_but_accepts_native_small_crop(monkeypatch):
    monkeypatch.setattr(
        cv2, "Laplacian", Mock(side_effect=AssertionError("must bypass"))
    )
    accepted, info = quality_gate(np.zeros((2, 3, 4), np.uint8), enabled=False)
    assert accepted and info == {
        "reason": "disabled",
        "vol": None,
        "hf_ratio": None,
        "w": 3,
        "h": 2,
    }


def test_quality_blur_and_zero_spectrum(sharp_crop):
    _, sharp = quality_gate(sharp_crop)
    accepted, blurred = quality_gate(cv2.GaussianBlur(sharp_crop, (15, 15), 4))
    assert not accepted
    assert blurred["vol"] < sharp["vol"] and blurred["hf_ratio"] < sharp["hf_ratio"]
    accepted, blank = quality_gate(np.zeros((20, 80), np.uint8))
    assert not accepted and blank["vol"] == 0 and blank["hf_ratio"] == 0
    assert quality_gate(np.zeros((20, 80), np.uint8), vol_thresh=0, fft_thresh=0)[0]


def test_quality_noncontiguous_native_crop(sharp_crop):
    accepted, info = quality_gate(sharp_crop[::-1, ::-1])
    assert accepted and info["w"] == 96


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vol_thresh": -1},
        {"vol_thresh": float("nan")},
        {"vol_thresh": float("inf")},
        {"fft_thresh": -0.1},
        {"fft_thresh": 1.1},
        {"fft_thresh": "0.1"},
        {"min_w": 0},
        {"min_h": -1},
        {"min_w": 1.5},
        {"min_h": True},
    ],
)
def test_quality_invalid_configuration(kwargs, sharp_crop):
    with pytest.raises(ValueError):
        quality_gate(sharp_crop, **kwargs)


def test_executor_atomic_burst_exhaustion_and_recovery():
    pool = BoundedExecutor()
    release = threading.Event()
    workers_started = threading.Barrier(3)
    submitters = threading.Barrier(16)

    def job():
        workers_started.wait(timeout=5)
        assert release.wait(5)
        return 7

    def submit(_):
        submitters.wait(timeout=5)
        return pool.try_submit(job)

    try:
        with ThreadPoolExecutor(max_workers=16) as callers:
            futures = list(callers.map(submit, range(16)))
        admitted = [f for f in futures if f is not None]
        assert len(admitted) == 6
        workers_started.wait(timeout=5)
        assert pool.in_flight_count == 6
        assert pool.pending_count == 4
        assert pool.try_submit(lambda: None) is None
        assert pool.cancel_pending() == 4
        assert pool.cancel_pending() == 0
        assert pool.in_flight_count == 2 and pool.pending_count == 0
        replacement = pool.try_submit(lambda value: value, value=9)
        assert replacement is not None
        release.set()
        assert replacement.result(timeout=5) == 9
    finally:
        release.set()
        pool.shutdown()
    assert pool.in_flight_count == pool.pending_count == 0
    assert pool.try_submit(lambda: None) is None


@pytest.mark.parametrize("max_queue", [0, 1, 4])
def test_executor_queue_capacity_and_direct_cancellation(max_queue):
    pool = BoundedExecutor(max_workers=1, max_queue=max_queue)
    started, release = threading.Event(), threading.Event()

    def blocking():
        started.set()
        assert release.wait(5)

    try:
        running = pool.try_submit(blocking)
        assert running is not None and started.wait(5)
        queued = [pool.try_submit(lambda: None) for _ in range(max_queue)]
        assert all(f is not None for f in queued)
        assert pool.pending_count == max_queue
        assert pool.in_flight_count == 1 + max_queue
        assert pool.try_submit(lambda: None) is None
        assert not running.cancel()
        if queued:
            assert queued[0].cancel()
            assert queued[0].cancel()
            replacement = pool.try_submit(lambda: None)
            assert replacement is not None
            assert pool.try_submit(lambda: None) is None
    finally:
        release.set()
        pool.shutdown()


def test_executor_job_exception_returns_capacity():
    pool = BoundedExecutor(max_workers=1, max_queue=0)
    release, completed = threading.Event(), threading.Event()

    def fail():
        assert release.wait(5)
        raise RuntimeError("job failed")

    try:
        future = pool.try_submit(fail)
        assert future is not None
        future.add_done_callback(lambda _: completed.set())
        release.set()
        with pytest.raises(RuntimeError, match="job failed"):
            future.result(timeout=5)
        assert completed.wait(5)
        assert pool.in_flight_count == 0
        replacement = pool.try_submit(lambda: 42)
        assert replacement is not None and replacement.result(timeout=5) == 42
    finally:
        release.set()
        pool.shutdown()


def test_executor_submission_exception_and_inline_callback(monkeypatch):
    pool = BoundedExecutor(max_workers=1, max_queue=0)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                pool._executor,
                "submit",
                Mock(side_effect=RuntimeError("submit failed")),
            )
            with pytest.raises(RuntimeError, match="submit failed"):
                pool.try_submit(lambda: None)
        assert pool.in_flight_count == 0
        from concurrent.futures import Future

        finished = Future()
        finished.set_result(10)
        monkeypatch.setattr(pool._executor, "submit", lambda *args, **kwargs: finished)
        for _ in range(10):
            assert pool.try_submit(lambda: None).result() == 10
        assert pool.pending_count == pool.in_flight_count == 0
    finally:
        pool.shutdown()


@pytest.mark.parametrize("cancel", [True, False])
def test_executor_shutdown_cancellation(cancel):
    pool = BoundedExecutor(max_workers=1, max_queue=1)
    started, release = threading.Event(), threading.Event()

    def blocking():
        started.set()
        assert release.wait(5)

    try:
        running = pool.try_submit(blocking)
        assert running is not None and started.wait(5)
        queued = pool.try_submit(lambda: 1)
        assert queued is not None
        pool.shutdown(wait=False, cancel_futures=cancel)
        assert queued.cancelled() is cancel
        assert pool.try_submit(lambda: None) is None
        assert pool.in_flight_count == (1 if cancel else 2)
        release.set()
        if not cancel:
            assert queued.result(timeout=5) == 1
    finally:
        release.set()
        pool.shutdown()
    assert pool.in_flight_count == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_workers": 0},
        {"max_workers": -1},
        {"max_workers": 1.5},
        {"max_workers": True},
        {"max_queue": -1},
        {"max_queue": 1.2},
        {"max_queue": False},
    ],
)
def test_executor_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        BoundedExecutor(**kwargs)


def test_thermal_thresholds_hysteresis_and_sensor_failure():
    reader = Mock()
    throttle = ThermalThrottle(temperature_reader=reader)
    assert throttle.snapshot() == {"temp": None, "stride": 2, "status": "not_started"}
    last_temp = None
    cases = [
        (77, 1),
        (81.9, 1),
        (82, 2),
        (85.9, 2),
        (86, 4),
        (85, 4),
        (82, 4),
        (79, 4),
        (None, 4),
        (78, 1),
        (None, 2),
        (float("nan"), 2),
        (float("inf"), 2),
        (77, 1),
    ]
    for temperature, expected_stride in cases:
        reader.return_value = temperature
        throttle._poll_once()
        failed = temperature is None or not np.isfinite(temperature)
        if not failed:
            last_temp = temperature
        assert throttle.snapshot() == {
            "temp": last_temp,
            "stride": expected_stride,
            "status": "sensor_error" if failed else "ok",
        }
    reader.side_effect = OSError("no sensor")
    throttle._poll_once()
    assert throttle.snapshot() == {"temp": 77, "stride": 2, "status": "sensor_error"}
    throttle.stop()


def test_thermal_lazy_daemon_and_prompt_stop():
    called, release = threading.Event(), threading.Event()

    def reader():
        called.set()
        assert release.wait(5)
        return 70

    throttle = ThermalThrottle(temperature_reader=reader, poll_seconds=60)
    assert throttle._thread is None and not called.is_set()
    assert throttle.stride == 2
    try:
        assert called.wait(5)
        thread = throttle._thread
        assert thread is not None and thread.daemon
        assert throttle.stride == 2 and throttle._thread is thread
    finally:
        release.set()
        throttle.stop()
    assert not thread.is_alive()
    assert throttle.snapshot()["status"] == "stopped"
    throttle.stride
    assert throttle._thread is thread
    throttle.stop()


def test_thermal_disabled_and_stopped_before_start_never_read():
    reader = Mock(side_effect=AssertionError("must not read"))
    disabled = ThermalThrottle(enabled=False, temperature_reader=reader)
    assert disabled.stride == 1
    assert disabled.snapshot() == {"temp": None, "stride": 1, "status": "disabled"}
    disabled.stop()
    stopped = ThermalThrottle(temperature_reader=reader)
    stopped.stop()
    assert stopped.stride == 2 and stopped._thread is None
    reader.assert_not_called()


def test_thermal_nvml_preferred_and_shutdown(monkeypatch):
    throttle = ThermalThrottle(device_index=3)
    nvml = SimpleNamespace(
        nvmlInit=Mock(),
        nvmlDeviceGetHandleByIndex=Mock(return_value="gpu3"),
        NVML_TEMPERATURE_GPU=0,
        nvmlDeviceGetTemperature=Mock(return_value=83),
        nvmlShutdown=Mock(),
    )
    monkeypatch.setattr(runtime.importlib, "import_module", Mock(return_value=nvml))
    smi = Mock(side_effect=AssertionError("NVML succeeds; no fallback"))
    monkeypatch.setattr(runtime.subprocess, "run", smi)
    assert throttle._read_temperature() == 83
    assert throttle._read_temperature() == 83
    nvml.nvmlInit.assert_called_once()
    nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(3)
    nvml.nvmlDeviceGetTemperature.assert_called_with("gpu3", 0)
    smi.assert_not_called()
    throttle.stop()
    throttle._run()
    nvml.nvmlShutdown.assert_called_once()


@pytest.mark.parametrize("nvml_value", [None, float("nan")])
def test_thermal_nvidia_smi_fallback_is_bounded_and_device_specific(
    monkeypatch, nvml_value
):
    if nvml_value is None:
        importer = Mock(side_effect=ImportError("NVML unavailable"))
    else:
        importer = Mock(
            return_value=SimpleNamespace(
                nvmlInit=Mock(),
                nvmlDeviceGetHandleByIndex=Mock(return_value="gpu2"),
                NVML_TEMPERATURE_GPU=0,
                nvmlDeviceGetTemperature=Mock(return_value=nvml_value),
            )
        )
    monkeypatch.setattr(runtime.importlib, "import_module", importer)
    smi = Mock(return_value=SimpleNamespace(stdout="84\n"))
    monkeypatch.setattr(runtime.subprocess, "run", smi)
    throttle = ThermalThrottle(device_index=2)
    throttle._poll_once()
    assert throttle.snapshot() == {"temp": 84, "stride": 2, "status": "ok"}
    args, kwargs = smi.call_args
    assert "--id=2" in args[0]
    assert "--query-gpu=temperature.gpu" in args[0]
    assert kwargs == {"capture_output": True, "text": True, "check": True, "timeout": 1}


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError(),
        subprocess.TimeoutExpired("nvidia-smi", 1),
        subprocess.CalledProcessError(1, "nvidia-smi"),
    ],
)
def test_thermal_all_sensors_fail_conservatively(monkeypatch, failure):
    monkeypatch.setattr(
        runtime.importlib, "import_module", Mock(side_effect=ImportError())
    )
    monkeypatch.setattr(runtime.subprocess, "run", Mock(side_effect=failure))
    throttle = ThermalThrottle()
    throttle._poll_once()
    assert throttle.snapshot() == {"temp": None, "stride": 2, "status": "sensor_error"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 86},
        {"recover_threshold": 82},
        {"hot_threshold": 81},
        {"threshold": float("nan")},
        {"poll_seconds": 0},
        {"poll_seconds": -1},
        {"poll_seconds": float("inf")},
        {"device_index": -1},
        {"device_index": 0.5},
        {"device_index": True},
        {"temperature_reader": 123},
    ],
)
def test_thermal_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ThermalThrottle(**kwargs)


@pytest.mark.parametrize("timeout", [-1, float("nan"), float("inf")])
def test_thermal_invalid_stop_timeout(timeout):
    with pytest.raises(ValueError):
        ThermalThrottle(temperature_reader=lambda: 70).stop(timeout)
