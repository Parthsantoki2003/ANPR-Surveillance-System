"""Bounded, per-camera ByteTrack association; no OCR or source-FPS dependence."""

import logging
from dataclasses import dataclass, field
from itertools import count
from numbers import Integral
from threading import Lock, RLock

import numpy as np
import supervision as sv

logger = logging.getLogger(__name__)
_id_counter = count(1)
_id_lock = Lock()


@dataclass
class _Record:
    external_id: int
    created_step: int
    last_step: int
    consecutive: int = 0


@dataclass
class _Camera:
    tracker: sv.ByteTrack
    records: dict[int, _Record] = field(default_factory=dict)


class CameraTrackers:
    """Serialize camera updates and retain only live/buffered track metadata.

    IDs are process-wide and never reused, even by a new manager. ``age`` is
    inference updates since track creation (including gaps); ``consecutive``
    counts uninterrupted observed updates. Active IDs include buffered tracks.
    Cameras remain allocated until explicitly reset, even when they are empty.
    """

    def __init__(
        self,
        track_threshold: float = 0.5,
        track_buffer: int = 30,
        match_threshold: float = 0.8,
        max_cameras: int = 64,
        max_detections: int = 100,
    ) -> None:
        for name, value in (
            ("track_threshold", track_threshold),
            ("match_threshold", match_threshold),
        ):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and between 0 and 1")
        for name, value, minimum in (
            ("track_buffer", track_buffer, 0),
            ("max_cameras", max_cameras, 1),
            ("max_detections", max_detections, 1),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        self._track_threshold = float(track_threshold)
        self._track_buffer = int(track_buffer)
        self._match_threshold = float(match_threshold)
        self._max_cameras = int(max_cameras)
        self._max_detections = int(max_detections)
        self._cameras: dict[str, _Camera] = {}
        self._lock = RLock()

    @staticmethod
    def _validate_camera_id(camera_id: str) -> None:
        if not isinstance(camera_id, str):
            raise ValueError("camera_id must be a string")

    def _detections(
        self, detections: np.ndarray, frame_shape: tuple[int, int]
    ) -> sv.Detections:
        if len(frame_shape) != 2 or any(
            isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
            for size in frame_shape
        ):
            raise ValueError(
                "frame_shape must contain positive integer (height, width)"
            )
        array = np.asarray(detections, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 6:
            raise ValueError("detections must have shape (N, 6)")
        valid = (
            np.isfinite(array).all(axis=1)
            & (array[:, 4] > 0.1)
            & (array[:, 4] <= 1)
            & (array[:, 5] >= 0)
            & (array[:, 5] <= np.iinfo(np.int32).max)
            & (array[:, 5] == np.floor(array[:, 5]))
        )
        array = array[valid].copy()
        height, width = frame_shape
        array[:, [0, 2]] = np.clip(array[:, [0, 2]], 0, width)
        array[:, [1, 3]] = np.clip(array[:, [1, 3]], 0, height)
        array = array[(array[:, 2] > array[:, 0]) & (array[:, 3] > array[:, 1])]
        if len(array) > self._max_detections:
            logger.warning(
                "Limiting %d valid detections to %d highest scores",
                len(array),
                self._max_detections,
            )
            array = array[
                np.argsort(-array[:, 4], kind="stable")[: self._max_detections]
            ]
        return sv.Detections(
            xyxy=array[:, :4], confidence=array[:, 4], class_id=array[:, 5].astype(int)
        )

    def update(
        self,
        camera_id: str,
        detections: np.ndarray,
        frame_shape: tuple[int, int],
    ) -> tuple[list[dict], set[int]]:
        """Return observed records and IDs retired on this inference update.

        Malformed array/frame shapes raise ValueError. Invalid detection rows
        (nonfinite, invalid score/class, or empty clipped box) are discarded.
        Boxes returned are integer pixel xyxy, suitable for half-open crops.
        Low scores above .1 reach ByteTrack's second association pass.
        """
        with self._lock:
            self._validate_camera_id(camera_id)
            camera = self._cameras.get(camera_id)
            if camera is None and len(self._cameras) >= self._max_cameras:
                raise ValueError(
                    "Camera tracker capacity reached; reset a camera first"
                )
            raw = self._detections(detections, frame_shape)
            if camera is None:
                camera = _Camera(
                    sv.ByteTrack(
                        track_activation_threshold=self._track_threshold,
                        lost_track_buffer=self._track_buffer,
                        minimum_matching_threshold=self._match_threshold,
                        frame_rate=30,
                    )
                )
                self._cameras[camera_id] = camera
            tracker = camera.tracker
            input_boxes = raw.xyxy.copy()
            input_scores = raw.confidence.copy()
            input_classes = raw.class_id.copy()
            observed = tracker.update_with_detections(raw)
            step = tracker.frame_id
            # 0.25.0 retains newly removed tracks in lost_tracks for one update.
            # Remove them now so expired tracks cannot be resurrected next time.
            tracker.lost_tracks = [
                track
                for track in tracker.lost_tracks
                if step - track.frame_id <= self._track_buffer
            ]
            retained = {
                track.external_track_id: track
                for track in (*tracker.tracked_tracks, *tracker.lost_tracks)
                if track.is_activated
            }
            tentative = [
                track
                for track in tracker.tracked_tracks
                if not track.is_activated and track.frame_id == step
            ]
            retained.update(
                {track.external_track_id: track for track in tentative}
            )
            retired = set()
            for internal_id, record in list(camera.records.items()):
                if internal_id not in retained:
                    retired.add(record.external_id)
                    del camera.records[internal_id]
            result = []
            observed_ids: set[int] = set()
            if observed.tracker_id is not None:
                for bbox, confidence, class_id, supervision_id in zip(
                    observed.xyxy,
                    observed.confidence,
                    observed.class_id,
                    observed.tracker_id,
                ):
                    supervision_id = int(supervision_id)
                    observed_ids.add(supervision_id)
                    record = camera.records.get(supervision_id)
                    if record is None:
                        with _id_lock:
                            external_id = next(_id_counter)
                        record = _Record(
                            external_id,
                            retained[supervision_id].start_frame,
                            step,
                        )
                        camera.records[supervision_id] = record
                    record.consecutive = (
                        record.consecutive + 1
                        if record.last_step == step - 1
                        else 1
                    )
                    record.last_step = step
                    result.append(
                        {
                            "track_id": record.external_id,
                            "bbox": (
                                int(np.floor(bbox[0])),
                                int(np.floor(bbox[1])),
                                int(np.ceil(bbox[2])),
                                int(np.ceil(bbox[3])),
                            ),
                            "confidence": float(confidence),
                            "class_id": int(class_id),
                            "consecutive": record.consecutive,
                            "age": int(step - record.created_step + 1),
                            "tentative": False,
                        }
                    )

            for track in tentative:
                supervision_id = int(track.external_track_id)
                if supervision_id < 0 or supervision_id in observed_ids:
                    continue
                bbox = np.asarray(track.tlbr, dtype=np.float64)
                if not np.isfinite(bbox).all():
                    continue
                x1, y1, x2, y2 = bbox
                widths = np.maximum(0.0, np.minimum(input_boxes[:, 2], x2) - np.maximum(input_boxes[:, 0], x1))
                heights = np.maximum(0.0, np.minimum(input_boxes[:, 3], y2) - np.maximum(input_boxes[:, 1], y1))
                intersection = widths * heights
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                input_areas = np.maximum(0.0, input_boxes[:, 2] - input_boxes[:, 0]) * np.maximum(0.0, input_boxes[:, 3] - input_boxes[:, 1])
                iou = intersection / np.maximum(area + input_areas - intersection, 1.0)
                if not len(iou) or float(iou.max()) < 0.3:
                    continue
                match = int(iou.argmax())
                record = camera.records.get(supervision_id)
                if record is None:
                    with _id_lock:
                        external_id = next(_id_counter)
                    record = _Record(external_id, int(track.start_frame), step)
                    camera.records[supervision_id] = record
                record.consecutive = (
                    record.consecutive + 1
                    if record.last_step == step - 1
                    else 1
                )
                record.last_step = step
                result.append(
                    {
                        "track_id": record.external_id,
                        "bbox": (
                            int(np.floor(x1)),
                            int(np.floor(y1)),
                            int(np.ceil(x2)),
                            int(np.ceil(y2)),
                        ),
                        "confidence": float(input_scores[match]),
                        "class_id": int(input_classes[match]),
                        "consecutive": record.consecutive,
                        "age": int(step - record.created_step + 1),
                        "tentative": True,
                    }
                )
            return result, retired

    def active_ids(self, camera_id: str) -> set[int]:
        """Return a snapshot of observed IDs still tracked or in the lost buffer."""
        with self._lock:
            self._validate_camera_id(camera_id)
            camera = self._cameras.get(camera_id)
            return (
                {record.external_id for record in camera.records.values()}
                if camera
                else set()
            )

    def reset(self, camera_id: str | None = None) -> set[int]:
        """Remove one camera, or all cameras, returning their active external IDs."""
        with self._lock:
            if camera_id is not None:
                self._validate_camera_id(camera_id)
                camera = self._cameras.pop(camera_id, None)
                return (
                    {record.external_id for record in camera.records.values()}
                    if camera
                    else set()
                )
            removed = {
                record.external_id
                for camera in self._cameras.values()
                for record in camera.records.values()
            }
            self._cameras.clear()
            return removed
