"""Bounded OCR read lifecycle, independent of detector and reader models."""

from __future__ import annotations

import logging
import math
import threading
import time
from concurrent.futures import Future
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

_LOG = logging.getLogger(__name__)


@dataclass(eq=False)
class _Track:
    camera_id: str
    track_id: int
    last_seen: float
    consecutive: int = 0
    metadata: dict = field(default_factory=dict)
    seen: set = field(default_factory=set)
    candidate: dict | None = None
    quality: float = -1.0
    sharpness: float = 0.0
    ready_at: float = 0.0
    attempts: int = 0
    attempted: set = field(default_factory=set)
    last_sharpness: float = 0.0
    last_attempt: float = -math.inf
    retry_at: float | None = None
    retry_job: dict | None = None
    pending: Future | None = None
    pending_job: dict | None = None
    best: dict | None = None
    best_score: float = -1.0
    reason: str | None = None
    publishing: bool = False
    finalized: bool = False


def _arrays(value, found):
    if isinstance(value, np.ndarray):
        found[id(value)] = value.nbytes
    elif isinstance(value, dict):
        for item in value.values():
            _arrays(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _arrays(item, found)


def _quality(crop, metadata: dict | None = None):
    """Native-resolution Laplacian variance combined with full-vehicle framing and scale readiness."""
    gray = crop.astype(np.float32)
    if gray.ndim == 3:
        gray = gray.mean(axis=2)
    if min(gray.shape[:2]) < 3:
        return 0.0, 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4 * gray[1:-1, 1:-1]
    )
    sharpness = float(lap.var())
    area_factor = min(1.0, gray.size / 6400)
    if not metadata or not any(
        k in metadata for k in ("x1", "y1", "x2", "y2", "has_localized_plate", "plate_conf")
    ):
        return sharpness * area_factor, sharpness

    # Full-vehicle framing & sweet-spot scale readiness:
    # 1. Penalize vehicles clipped by the frame edge so half-cut vehicles never beat full captures.
    x1 = float(metadata.get("x1", 0.1))
    y1 = float(metadata.get("y1", 0.1))
    x2 = float(metadata.get("x2", 0.9))
    y2 = float(metadata.get("y2", 0.8))
    edge_penalty = 1.0
    if x1 <= 0.008 or y1 <= 0.008 or x2 >= 0.992 or y2 >= 0.988:
        edge_penalty = 0.35
    elif y2 >= 0.968:
        edge_penalty = 0.65

    # 2. Reward larger vehicle/plate resolution in the sweet-spot zone (y2 in 0.52..0.96)
    box_area_ratio = max(0.008, (x2 - x1) * (y2 - y1))
    scale_bonus = min(4.2, max(0.45, (box_area_ratio / 0.022) ** 0.72))
    sweet_spot_bonus = 1.40 if 0.50 <= y2 <= 0.96 else 0.80

    # 3. Strongly reward candidates that have a real detector-localized plate box
    plate_conf = float(metadata.get("plate_conf", 0.0) or 0.0)
    has_plate = bool(metadata.get("has_localized_plate")) or plate_conf > 0.0
    plate_bonus = (2.6 + plate_conf * 1.8) if has_plate else 1.0

    # Cap raw sharpness contribution so distant high-frequency asphalt/grille noise
    # cannot lock out a larger, well-framed close-up vehicle capture.
    effective_sharpness = min(sharpness, 380.0) + max(0.0, sharpness - 380.0) * 0.12
    readiness_quality = (
        effective_sharpness
        * area_factor
        * edge_penalty
        * scale_bonus
        * sweet_spot_bonus
        * plate_bonus
    )
    return readiness_quality, effective_sharpness * scale_bonus * edge_penalty


class ReadCoordinator:
    """`submit` accepts a retained candidate, not necessarily an admitted OCR job.

    `tick` drives settle, admission, expiry and publication; a single optional daemon
    calls it every 50ms. Saturation consumes no attempt. Stable publication requires
    strictly greater confidence. Reset invalidates callbacks, but cannot retract an
    external publish already in progress (publishers should check camera epochs).
    """

    def __init__(
        self,
        executor,
        process: Callable[[dict], dict],
        publish: Callable[[dict], None],
        stable_frames=5,
        final_confidence=0.8,
        max_attempts=3,
        retry_gap_seconds=1.0,
        sharpness_gain=0.9,
        max_tracks=256,
        max_crop_bytes=96 * 1024**2,
        idle_seconds=5.0,
        settle_seconds=0.15,
        clock=time.monotonic,
        autostart=True,
    ):
        self.executor, self.process, self.publish = executor, process, publish
        self.stable_frames, self.final_confidence = stable_frames, final_confidence
        self.max_attempts, self.retry_gap_seconds = max_attempts, retry_gap_seconds
        self.sharpness_gain, self.max_tracks = sharpness_gain, max_tracks
        self.max_crop_bytes, self.idle_seconds = max_crop_bytes, idle_seconds
        self.settle_seconds, self.clock = settle_seconds, clock
        self._lock = threading.RLock()
        self._tracks = {}
        self._stop = threading.Event()
        self._closed = False
        self._thread = None
        if autostart:
            self._thread = threading.Thread(
                target=self._pump, daemon=True, name="anpr-reads"
            )
            self._thread.start()

    @property
    def pending_count(self):
        with self._lock:
            return sum(t.pending is not None for t in self._tracks.values())

    @property
    def state_count(self):
        with self._lock:
            return len(self._tracks)

    def _bytes(self, replaced=None, extra=None):
        arrays = {}
        for track in self._tracks.values():
            for value in (
                None if track is replaced else track.candidate,
                track.pending_job,
                track.retry_job,
                track.best,
            ):
                _arrays(value, arrays)
        _arrays(extra, arrays)
        return sum(arrays.values())

    @property
    def retained_bytes(self):
        with self._lock:
            return self._bytes()

    def observe(self, camera_id: str, tracks: list[dict], lost: set[int]) -> None:
        with self._lock:
            if self._closed:
                return
            now = self.clock()
            for metadata in tracks:
                key = (camera_id, int(metadata["track_id"]))
                track = self._tracks.get(key)
                if track is None:
                    if len(self._tracks) >= self.max_tracks:
                        continue  # Refuse new identities; never evict active work.
                    track = self._tracks[key] = _Track(*key, now)
                track.last_seen = now
                if not track.finalized:
                    track.metadata = dict(metadata)
                    track.consecutive = int(metadata.get("consecutive", 0))
            for track_id in lost:
                key = (camera_id, track_id)
                track = self._tracks.get(key)
                if track is not None:
                    if track.finalized:
                        del self._tracks[key]
                    else:
                        track.reason = track.reason or "lost"
        self.tick()

    def submit(
        self,
        camera_id: str,
        track_id: int,
        crop: np.ndarray,
        plate_crop: np.ndarray | None,
        metadata: dict,
        observation_id: str,
    ) -> bool:
        with self._lock:
            track = self._tracks.get((camera_id, track_id))
            if (
                self._closed
                or track is None
                or track.finalized
                or track.publishing
                or track.reason
                or track.attempts >= self.max_attempts
                or observation_id in track.seen
            ):
                return False
            if (
                not isinstance(crop, np.ndarray)
                or crop.ndim not in (2, 3)
                or not crop.size
            ):
                return False
            if plate_crop is not None and (
                not isinstance(plate_crop, np.ndarray)
                or plate_crop.ndim not in (2, 3)
                or not plate_crop.size
            ):
                return False
            required = crop.nbytes + (
                plate_crop.nbytes if plate_crop is not None else 0
            )
            if self._bytes(replaced=track) + required > self.max_crop_bytes:
                return False
            merged_meta = {**track.metadata, **metadata}
            use_vehicle_crop_score = (
                "x1" in merged_meta and not merged_meta.get("has_localized_plate")
            )
            score_crop = (
                crop
                if (use_vehicle_crop_score or plate_crop is None)
                else plate_crop
            )
            quality, sharpness = _quality(score_crop, merged_meta)
            track.seen.add(observation_id)
            has_roi = bool(
                track.candidate is not None
                and track.candidate.get("plate_crop") is not None
            )
            roi_upgrade = plate_crop is not None and not has_roi
            # Allow progressive framing upgrades as an unread vehicle approaches
            # the camera, even if an earlier distant frame had high background texture.
            unread_retry_due = (
                track.attempts > 0
                and track.best is None
                and (self.clock() - track.last_attempt) >= self.retry_gap_seconds
                and quality > 0
            )
            retry_candidate = (
                track.attempts > 0
                and quality > 0
                and (
                    quality >= track.quality * self.sharpness_gain
                    or unread_retry_due
                )
            )
            if not roi_upgrade and quality <= track.quality and not retry_candidate:
                return False
            job = dict(
                camera_id=camera_id,
                track_id=track_id,
                crop=crop.copy(),
                plate_crop=None if plate_crop is None else plate_crop.copy(),
                metadata=merged_meta,
                observation_id=observation_id,
            )
            if track.candidate is None:
                track.ready_at = self.clock() + self.settle_seconds
            track.candidate = job
            track.quality = (
                quality if (roi_upgrade or unread_retry_due) else max(track.quality, quality)
            )
            track.sharpness = sharpness
        self.tick()
        return True

    def _eligible_job(self, track, now):
        if track.pending is not None or track.attempts >= self.max_attempts:
            return None
        if track.reason and track.attempts:
            return None
        if track.retry_at is not None:
            return track.retry_job if now >= track.retry_at else None
        job = track.candidate
        if job is None or job["observation_id"] in track.attempted:
            return None
        if not track.attempts:
            return job if track.reason or now >= track.ready_at else None
        if now - track.last_attempt + 1e-9 >= self.retry_gap_seconds and (
            track.sharpness >= track.last_sharpness * self.sharpness_gain
            or track.best is None
        ):
            return job
        return None

    def tick(self) -> None:
        callbacks, publications = [], []
        with self._lock:
            if self._closed:
                return
            now = self.clock()
            for key, track in list(self._tracks.items()):
                expired = now - track.last_seen >= self.idle_seconds
                if track.finalized:
                    if expired:
                        del self._tracks[key]
                    continue
                if track.publishing:
                    continue
                if expired:
                    track.reason = track.reason or "idle"
                stable = (
                    track.best is not None
                    and track.consecutive >= self.stable_frames
                    and track.best.get("confidence", 0) > self.final_confidence
                )
                if track.pending is not None:
                    continue
                terminal = track.reason is not None
                needs_first = (
                    terminal and not track.attempts and track.candidate is not None
                )
                if (terminal and not needs_first) or stable:
                    record = dict(track.best or track.candidate or {})
                    record.setdefault("metadata", dict(track.metadata))
                    record.setdefault("crop", None)
                    record.setdefault("plate_crop", None)
                    if track.best is None or not record.get("text"):
                        record.update(text="", confidence=0.0, status="no_read")
                    record.update(
                        camera_id=track.camera_id,
                        track_id=track.track_id,
                        reason=track.reason or "stable",
                    )
                    track.publishing = True
                    publications.append((key, track, record))
                    continue
                job = self._eligible_job(track, now)
                if job is None:
                    continue
                try:
                    future = self.executor.try_submit(self.process, job)
                except Exception:
                    _LOG.exception("OCR admission failed")
                    continue
                if future is None:
                    continue
                track.pending, track.pending_job = future, job
                track.attempts += 1
                track.attempted.add(job["observation_id"])
                track.last_attempt = now
                if job is track.candidate:
                    track.last_sharpness = track.sharpness
                track.retry_at, track.retry_job = None, None
                callbacks.append((key, track, future, job))
        for key, track, future, job in callbacks:
            future.add_done_callback(
                lambda f, k=key, t=track, j=job: self._complete(k, t, f, j)
            )
        for key, track, record in publications:
            with self._lock:
                if self._tracks.get(key) is not track:
                    continue
            try:
                self.publish(record)
            except Exception:
                _LOG.exception("Read publication failed; retaining result for retry")
                with self._lock:
                    if self._tracks.get(key) is track:
                        track.publishing = False
                continue
            with self._lock:
                if self._tracks.get(key) is track:
                    if track.reason in ("lost", "idle"):
                        del self._tracks[key]
                    else:
                        marker = _Track(
                            track.camera_id, track.track_id, track.last_seen
                        )
                        marker.finalized = True
                        self._tracks[key] = marker

    def _complete(self, key, track, future, job):
        try:
            result = dict(future.result())
            confidence = float(result.get("confidence", 0))
            sharpness = float(result.get("sharpness", 0))
            retry_after = float(result.get("retry_after", 0) or 0)
            score = confidence * sharpness if result.get("text") else -1.0
        except Exception:
            _LOG.exception("OCR processing failed")
            result, score, retry_after = {}, -1.0, 0.0
        with self._lock:
            if self._tracks.get(key) is not track or track.pending is not future:
                return
            track.pending, track.pending_job = None, None
            if score > track.best_score:
                record = {**job, **result}
                record.update(
                    camera_id=track.camera_id,
                    track_id=track.track_id,
                    metadata=job["metadata"],
                )
                # Reader-returned crops are optional; bound their additional retention.
                if self._bytes(extra=record) > self.max_crop_bytes:
                    record["plate_crop"] = job["plate_crop"]
                track.best, track.best_score = record, score
            if retry_after > 0 and track.attempts < self.max_attempts:
                track.retry_at, track.retry_job = self.clock() + retry_after, job
        self.tick()

    def flush(self, camera_id=None) -> None:
        with self._lock:
            for track in self._tracks.values():
                if not track.finalized and (
                    camera_id is None or camera_id == track.camera_id
                ):
                    track.reason = track.reason or "eof"
        self.tick()

    def reset(self, camera_id: str | None = None) -> None:
        with self._lock:
            removed = [
                self._tracks.pop(key)
                for key in list(self._tracks)
                if camera_id is None or key[0] == camera_id
            ]
        for track in removed:
            if track.pending is not None:
                track.pending.cancel()

    def _pump(self):
        while not self._stop.wait(0.05):
            try:
                self.tick()
            except Exception:
                _LOG.exception("Read lifecycle pump failed")

    def shutdown(self, wait=True) -> None:
        """Flush admitted work; never stop the executor."""
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0 if wait else 0)
        self.flush()
        if wait:
            with self._lock:
                futures = [
                    t.pending for t in self._tracks.values() if t.pending is not None
                ]
            if futures:
                wait_futures(futures, timeout=2.0)
            self.tick()
        with self._lock:
            self._closed = True
        self.reset()
