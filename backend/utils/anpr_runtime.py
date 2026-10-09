"""CPU-only admission controls for ANPR; independent of OCR/provider configuration."""

import importlib
import math
import subprocess
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from numbers import Integral, Real
from typing import Any, Callable

import cv2
import numpy as np

__all__ = ["quality_gate", "BoundedExecutor", "ThermalThrottle"]


def _finite_number(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _integer(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def quality_gate(
    crop: np.ndarray,
    vol_thresh: float = 100.0,
    fft_thresh: float = 0.15,
    min_w: int = 80,
    min_h: int = 20,
    enabled: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Check native size, Laplacian variance, and FFT magnitude ratio on the CPU.

    Threshold equality passes. FFT high frequencies are outside the centered
    circle of radius int(0.2 * min(h, w)); the ratio uses magnitudes, not power.
    Disabling bypasses quality thresholds, never uint8/shape/nonempty validation.
    Uncomputed metrics are None. Invalid configuration raises ValueError.
    """
    vol_thresh = _finite_number("vol_thresh", vol_thresh)
    fft_thresh = _finite_number("fft_thresh", fft_thresh)
    min_w = _integer("min_w", min_w, 1)
    min_h = _integer("min_h", min_h, 1)
    if vol_thresh < 0 or not 0 <= fft_thresh <= 1:
        raise ValueError("vol_thresh must be >= 0 and fft_thresh between 0 and 1")

    metadata: dict[str, Any] = {
        "reason": "invalid_crop",
        "vol": None,
        "hf_ratio": None,
        "w": 0,
        "h": 0,
    }
    if not isinstance(crop, np.ndarray):
        return False, metadata
    if crop.ndim >= 2:
        metadata.update(h=int(crop.shape[0]), w=int(crop.shape[1]))
    if (
        crop.dtype != np.uint8
        or crop.size == 0
        or crop.ndim not in (2, 3)
        or (crop.ndim == 3 and crop.shape[2] not in (3, 4))
    ):
        return False, metadata
    if not enabled:
        metadata["reason"] = "disabled"
        return True, metadata
    h, w = crop.shape[:2]
    if w < min_w or h < min_h:
        metadata["reason"] = "too_small"
        return False, metadata

    if crop.ndim == 2:
        gray = crop
    else:
        conversion = cv2.COLOR_BGR2GRAY if crop.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        gray = cv2.cvtColor(crop, conversion)
    vol = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    magnitudes = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    y, x = np.ogrid[:h, :w]
    radius = int(0.2 * min(h, w))
    high_frequency = (y - h // 2) ** 2 + (x - w // 2) ** 2 > radius**2
    total = float(magnitudes.sum())
    hf_ratio = float(magnitudes[high_frequency].sum() / total) if total else 0.0
    metadata.update(vol=vol, hf_ratio=hf_ratio)
    if vol < vol_thresh:
        metadata["reason"] = "blurry_vol"
    elif hf_ratio < fft_thresh:
        metadata["reason"] = "blurry_fft"
    else:
        metadata["reason"] = "accepted"
        return True, metadata
    return False, metadata


class BoundedExecutor:
    """Nonblocking admission with at most max_workers + max_queue live futures.

    try_submit returns None on saturation or after shutdown, and otherwise a
    Future. Submission errors propagate. Queued and running work both reserve
    capacity until completion or cancellation; no executor internals are used.
    """

    def __init__(
        self,
        max_workers: int = 2,
        max_queue: int = 4,
        thread_name_prefix: str = "PlateOCR",
    ) -> None:
        max_workers = _integer("max_workers", max_workers, 1)
        max_queue = _integer("max_queue", max_queue, 0)
        self._capacity = threading.BoundedSemaphore(max_workers + max_queue)
        self._lock = threading.RLock()
        self._futures: set[Future] = set()
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=thread_name_prefix
        )

    def try_submit(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Future | None:
        with self._lock:
            if self._closed or not self._capacity.acquire(blocking=False):
                return None
            try:
                future = self._executor.submit(fn, *args, **kwargs)
            except BaseException:
                self._capacity.release()
                raise
            self._futures.add(future)
            # Already-completed futures invoke callbacks inline (hence RLock).
            future.add_done_callback(self._release)
            return future

    def _release(self, future: Future) -> None:
        with self._lock:
            if future in self._futures:
                self._futures.remove(future)
                self._capacity.release()

    @property
    def pending_count(self) -> int:
        """Number of admitted futures currently queued (not running or done)."""
        with self._lock:
            return sum(not f.running() and not f.done() for f in self._futures)

    @property
    def in_flight_count(self) -> int:
        """Number of admitted futures that have not finished or been cancelled."""
        with self._lock:
            return sum(not f.done() for f in self._futures)

    def cancel_pending(self) -> int:
        with self._lock:
            futures = [f for f in self._futures if not f.running() and not f.done()]
        return sum(f.cancel() for f in futures)

    def shutdown(self, wait: bool = True, cancel_futures: bool = True) -> None:
        """Close admission; optionally cancel queued jobs and wait for running jobs."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)


class ThermalThrottle:
    """Lazy daemon temperature monitor exposing a conservative sampling stride.

    Strides are 1 below threshold, 2 at threshold, and 4 at hot_threshold.
    Once hot, stride 4 persists until temperature <= recover_threshold. Missing
    sensors retain the last temperature and at least stride 2 (including startup).
    Inject temperature_reader for CPU-only tests or another telemetry source.
    snapshot() does not start polling; reading stride starts it once. stop() is
    terminal and joins for at most timeout seconds. Custom readers should return
    promptly; arbitrary blocking injected code cannot be interrupted by stop().
    """

    def __init__(
        self,
        threshold: float = 82,
        hot_threshold: float = 86,
        recover_threshold: float = 78,
        poll_seconds: float = 2,
        device_index: int = 0,
        enabled: bool = True,
        temperature_reader: Callable[[], float | None] | None = None,
    ) -> None:
        self.threshold = _finite_number("threshold", threshold)
        self.hot_threshold = _finite_number("hot_threshold", hot_threshold)
        self.recover_threshold = _finite_number("recover_threshold", recover_threshold)
        self.poll_seconds = _finite_number("poll_seconds", poll_seconds)
        self.device_index = _integer("device_index", device_index, 0)
        if not self.recover_threshold < self.threshold < self.hot_threshold:
            raise ValueError("require recover_threshold < threshold < hot_threshold")
        if self.poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")
        if temperature_reader is not None and not callable(temperature_reader):
            raise ValueError("temperature_reader must be callable")
        self.enabled = bool(enabled)
        self._reader = temperature_reader or self._read_temperature
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._temp: float | None = None
        self._stride = 2 if self.enabled else 1
        self._status = "not_started" if self.enabled else "disabled"
        self._nvml: Any = None
        self._nvml_handle: Any = None

    @property
    def stride(self) -> int:
        with self._lock:
            if self.enabled and self._thread is None and not self._stop_event.is_set():
                self._thread = threading.Thread(
                    target=self._run, name="ANPRThermal", daemon=True
                )
                self._thread.start()
            return self._stride

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"temp": self._temp, "stride": self._stride, "status": self._status}

    def _poll_once(self) -> None:
        try:
            temperature = _finite_number("temperature", self._reader())
        except Exception:
            with self._lock:
                self._stride = max(2, self._stride)
                self._status = "sensor_error"
            return
        with self._lock:
            self._temp = temperature
            if self._stride == 4 and temperature > self.recover_threshold:
                self._stride = 4
            elif temperature >= self.hot_threshold:
                self._stride = 4
            elif temperature >= self.threshold:
                self._stride = 2
            else:
                self._stride = 1
            self._status = "ok"

    def _read_temperature(self) -> float:
        try:
            if self._nvml is None:
                nvml = importlib.import_module("pynvml")
                nvml.nvmlInit()
                self._nvml = nvml
            if self._nvml_handle is None:
                self._nvml_handle = self._nvml.nvmlDeviceGetHandleByIndex(
                    self.device_index
                )
            return _finite_number(
                "temperature",
                self._nvml.nvmlDeviceGetTemperature(
                    self._nvml_handle, self._nvml.NVML_TEMPERATURE_GPU
                ),
            )
        except Exception:
            if self._stop_event.is_set():
                raise
            result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.device_index}",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=1,
            )
            return _finite_number("temperature", float(result.stdout.strip()))

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                self._poll_once()
                if self._stop_event.wait(self.poll_seconds):
                    break
        finally:
            if self._nvml is not None:
                try:
                    self._nvml.nvmlShutdown()
                except Exception:
                    pass
            with self._lock:
                self._status = "stopped"

    def stop(self, timeout: float = 2) -> None:
        timeout = _finite_number("timeout", timeout)
        if timeout < 0:
            raise ValueError("timeout must be nonnegative")
        with self._lock:
            self._stop_event.set()
            thread = self._thread
            self._status = (
                "stopping" if thread is not None and thread.is_alive() else "stopped"
            )
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
