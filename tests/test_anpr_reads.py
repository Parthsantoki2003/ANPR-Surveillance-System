"""Deterministic coordinator contracts: no models, network, or worker threads."""

import concurrent.futures
import threading
import unittest
from unittest.mock import patch

import numpy as np

from backend.utils.anpr_reads import ReadCoordinator


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Executor:
    def __init__(self):
        self.jobs = []
        self.saturated = False

    def try_submit(self, fn, job):
        if self.saturated:
            return None
        future = concurrent.futures.Future()
        self.jobs.append((future, fn, job))
        return future

    def finish(self, index=-1, **result):
        self.jobs[index][0].set_result(result)


def image(level=20):
    return ((np.indices((80, 100)).sum(axis=0) % 2) * level).astype(np.uint8)


class ReadCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.executor, self.records = Clock(), Executor(), []
        self.reader = ReadCoordinator(
            self.executor,
            lambda job: {},
            self.records.append,
            clock=self.clock,
            autostart=False,
        )

    def tearDown(self):
        self.reader.reset()
        self.reader.shutdown(wait=False)

    def observe(self, consecutive=1, track_id=1, camera="cam"):
        self.reader.observe(
            camera,
            [
                dict(
                    track_id=track_id,
                    consecutive=consecutive,
                    vehicle_type="car",
                    cx=12,
                    cy=34,
                )
            ],
            set(),
        )

    def submit(self, level=20, observation="a", track_id=1, camera="cam"):
        return self.reader.submit(
            camera, track_id, image(level), None, {"display_style": "box"}, observation
        )

    def advance(self, seconds):
        self.clock.now += seconds
        self.reader.tick()

    def start(self, consecutive=1):
        self.observe(consecutive)
        self.assertTrue(self.submit())
        self.advance(0.15)
        self.assertEqual(len(self.executor.jobs), 1)

    def test_settle_and_single_pending_under_concurrent_submissions(self):
        self.observe()
        self.submit()
        self.assertEqual(self.reader.pending_count, 0)
        self.advance(0.15)
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda n: self.submit(30 + n, str(n)), range(16)))
        self.advance(2)
        self.assertEqual(self.reader.pending_count, 1)
        self.assertEqual(len(self.executor.jobs), 1)

    def test_saturation_is_not_pending_or_attempt(self):
        self.executor.saturated = True
        self.observe()
        self.submit()
        self.advance(1)
        self.assertEqual(self.reader.pending_count, 0)
        self.reader.flush()
        self.assertEqual(self.records, [])
        self.executor.saturated = False
        self.reader.tick()
        self.executor.finish(text="A", confidence=0.7, sharpness=20)
        self.assertEqual(self.records[0]["text"], "A")
        self.assertEqual(self.records[0]["reason"], "eof")

    def test_improving_retries_gap_best_product_and_attempt_limit(self):
        self.start()
        self.executor.finish(text="BEST", confidence=0.75, sharpness=100)
        self.assertFalse(self.submit(200, "a"))
        self.assertFalse(self.submit(10, "worse"))
        self.assertTrue(self.submit(30, "b"))
        self.advance(0.99)
        self.assertEqual(len(self.executor.jobs), 1)
        self.advance(0.01)
        self.executor.finish(text="HIGHCONF", confidence=0.99, sharpness=10)
        self.assertTrue(self.submit(40, "c"))
        self.advance(1)
        self.executor.finish(text="THIRD", confidence=0.5, sharpness=20)
        self.submit(50, "d")
        self.advance(1)
        self.assertEqual(len(self.executor.jobs), 3)
        self.reader.flush()
        self.assertEqual(self.records[0]["text"], "BEST")
        self.assertEqual(self.records[0]["confidence"], 0.75)
        self.assertEqual(self.records[0]["observation_id"], "a")

    def test_retries_independent_same_quality_frames_after_gap(self):
        """A second clear frame can corroborate OCR without artificial sharpening."""
        self.start()
        self.executor.finish(text="", confidence=0.0, sharpness=0.0)
        self.assertTrue(self.submit(20, "independent-frame"))
        self.advance(0.99)
        self.assertEqual(len(self.executor.jobs), 1)
        self.advance(0.01)
        self.assertEqual(len(self.executor.jobs), 2)
        self.executor.finish(1, text="AP05JEO", confidence=0.91, sharpness=6400)
        self.observe(consecutive=5)
        self.assertEqual(self.records[0]["text"], "AP05JEO")

    def test_retry_requires_sharpness_gain(self):
        self.start()
        self.executor.finish(text="A", confidence=0.5, sharpness=1)
        self.submit(21, "b")
        self.reader.sharpness_gain = 1.2
        self.advance(1)
        self.assertEqual(len(self.executor.jobs), 1)
        self.submit(30, "c")
        self.reader.tick()
        self.assertEqual(len(self.executor.jobs), 2)

    def test_cooldown_retries_same_image_only_after_delay(self):
        self.start()
        original = self.executor.jobs[0][2]
        self.executor.finish(text="", confidence=0, sharpness=0, retry_after=2)
        self.advance(1.99)
        self.assertEqual(len(self.executor.jobs), 1)
        self.advance(0.01)
        self.assertIs(self.executor.jobs[1][2], original)
        self.executor.finish(text="OK", confidence=0.9, sharpness=10)
        self.observe(5)
        self.assertEqual(self.records[0]["text"], "OK")

    def test_stable_five_strict_threshold_preserve_fields_and_release(self):
        self.start(consecutive=4)
        self.executor.finish(
            text="A",
            confidence=0.8,
            sharpness=10,
            reader="test",
            vision_metadata={"source": "local"},
            extra=42,
        )
        self.observe(5)
        self.assertEqual(self.records, [])
        self.submit(40, "b")
        self.advance(1)
        self.executor.finish(
            text="B",
            confidence=0.81,
            sharpness=20,
            reader="test",
            vision_metadata={"source": "local"},
            extra=42,
        )
        record = self.records[0]
        self.assertEqual(record["reason"], "stable")
        self.assertEqual(record["confidence"], 0.81)
        self.assertEqual(record["metadata"]["vehicle_type"], "car")
        self.assertEqual(record["reader"], "test")
        self.assertEqual(record["extra"], 42)
        self.assertEqual(self.reader.retained_bytes, 0)
        self.assertEqual(self.reader.state_count, 1)
        self.observe(20)
        self.assertFalse(self.submit(80, "c"))
        self.reader.flush()
        self.assertEqual(len(self.records), 1)
        self.reader.observe("cam", [], {1})
        self.assertEqual(self.reader.state_count, 0)

    def test_confident_read_waits_for_fifth_frame(self):
        self.start(4)
        self.executor.finish(text="A", confidence=0.9, sharpness=10)
        self.assertEqual(self.records, [])
        self.observe(5)
        self.assertEqual(len(self.records), 1)

    def test_lost_during_pending_preserves_event_order(self):
        self.start()
        self.reader.observe("cam", [], {1})
        self.assertEqual(self.records, [])
        self.executor.finish(text="LATE", confidence=0.5, sharpness=10)
        self.assertEqual(self.records[0]["reason"], "lost")
        self.assertEqual(self.records[0]["text"], "LATE")
        self.assertEqual(self.reader.state_count, 0)

    def test_lost_before_settle_attempts_once_and_missing_read(self):
        self.observe()
        self.submit()
        self.reader.observe("cam", [], {1})
        self.assertEqual(len(self.executor.jobs), 1)
        self.executor.finish(text="", confidence=0.4, sharpness=4, retry_after=2)
        self.assertEqual(self.records[0]["status"], "no_read")
        self.assertEqual(self.records[0]["confidence"], 0)
        self.observe(track_id=2)
        self.reader.observe("cam", [], {2})
        self.assertEqual(self.records[1]["track_id"], 2)
        self.assertEqual(self.records[1]["status"], "no_read")

    def test_camera_scoped_flush_and_no_read_metadata(self):
        self.observe(camera="a")
        self.observe(camera="b")
        self.reader.flush("a")
        self.assertEqual(len(self.records), 1)
        self.assertEqual(self.records[0]["reason"], "eof")
        self.assertEqual(self.records[0]["metadata"]["cx"], 12)
        self.reader.flush()
        self.assertEqual(len(self.records), 2)

    def test_cap_refuses_new_tracks_without_eviction_and_memory_before_copy(self):
        self.reader.max_tracks = 1
        self.observe()
        self.observe(track_id=2)
        self.assertEqual(self.reader.state_count, 1)
        self.assertFalse(self.submit(track_id=2))
        self.reader.max_crop_bytes = 1
        with patch(
            "backend.utils.anpr_reads._quality", side_effect=AssertionError("copied")
        ):
            self.assertFalse(self.submit())
        self.assertEqual(self.reader.retained_bytes, 0)
        self.reader.max_crop_bytes = 8000
        self.assertTrue(self.submit())
        self.assertEqual(self.reader.retained_bytes, 8000)
        self.assertTrue(self.submit(30, "b"))
        self.advance(0.15)
        self.assertFalse(self.submit(40, "c"))
        self.assertEqual(self.reader.retained_bytes, 8000)

    def test_crop_copy_ownership(self):
        self.observe()
        crop, plate = image(), image(40)
        self.reader.submit("cam", 1, crop, plate, {}, "owned")
        crop[:] = 0
        plate[:] = 0
        self.advance(0.15)
        job = self.executor.jobs[0][2]
        self.assertGreater(job["crop"].max(), 0)
        self.assertGreater(job["plate_crop"].max(), 0)
        self.assertFalse(np.shares_memory(job["crop"], crop))
        self.assertEqual(self.reader.retained_bytes, 16000)

    def test_same_frame_plate_roi_replaces_vehicle_only_candidate(self):
        """Keep the actual high-resolution plate crop for the settled OCR call."""
        self.observe()
        vehicle_crop, plate_crop = image(200), image(1)
        self.assertTrue(self.reader.submit("cam", 1, vehicle_crop, None, {}, "vehicle"))
        self.assertTrue(
            self.reader.submit("cam", 1, vehicle_crop, plate_crop, {}, "plate-roi")
        )
        candidate = self.reader._tracks[("cam", 1)].candidate
        self.assertIsNotNone(candidate["plate_crop"])
        np.testing.assert_array_equal(candidate["plate_crop"], plate_crop)
        self.advance(0.15)
        self.assertIs(self.executor.jobs[0][2]["plate_crop"], candidate["plate_crop"])

    def test_reset_late_running_future_identity_and_camera_isolation(self):
        self.start()
        self.executor.jobs[0][0].set_running_or_notify_cancel()
        self.observe(camera="other")
        self.reader.reset("cam")
        self.observe(5)
        self.executor.finish(0, text="OLD", confidence=0.99, sharpness=99)
        self.assertEqual(self.records, [])
        self.assertEqual(self.reader.state_count, 2)
        self.assertEqual(self.reader.pending_count, 0)
        self.assertEqual(self.reader.retained_bytes, 0)

    def test_idle_expiry_refresh_and_marker_expiry(self):
        self.start()
        self.executor.finish(text="A", confidence=0.7, sharpness=10)
        self.advance(4)
        self.observe()
        self.advance(4)
        self.assertEqual(self.records, [])
        self.advance(1)
        self.assertEqual(self.records[0]["reason"], "idle")
        self.assertEqual(self.reader.state_count, 0)
        self.observe(5)
        self.submit()
        self.advance(0.15)
        self.executor.finish(text="B", confidence=0.9, sharpness=10)
        self.advance(5)
        self.assertEqual(self.reader.state_count, 0)
        self.assertEqual(len(self.records), 2)

    def test_publish_failure_retains_and_retries_without_lock(self):
        self.start(5)
        calls = []

        def publisher(record):
            completed = threading.Event()
            thread = threading.Thread(
                target=lambda: (self.reader.state_count, completed.set())
            )
            thread.start()
            self.assertTrue(completed.wait(1), "publisher holds coordinator lock")
            thread.join()
            calls.append(record)
            if len(calls) == 1:
                raise RuntimeError("temporary sink outage")
            self.records.append(record)

        self.reader.publish = publisher
        with self.assertLogs("backend.utils.anpr_reads", level="ERROR"):
            self.executor.finish(text="A", confidence=0.9, sharpness=10)
        self.assertGreater(self.reader.retained_bytes, 0)
        self.reader.tick()
        self.reader.tick()
        self.assertEqual(len(self.records), 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.reader.retained_bytes, 0)

    def test_immediately_completed_future(self):
        def immediate(fn, job):
            future = concurrent.futures.Future()
            future.set_result(dict(text="A", confidence=0.9, sharpness=10))
            return future

        self.executor.try_submit = immediate
        self.observe(5)
        self.submit()
        self.advance(0.15)
        self.assertEqual(self.reader.pending_count, 0)
        self.assertEqual(len(self.records), 1)


if __name__ == "__main__":
    unittest.main()
