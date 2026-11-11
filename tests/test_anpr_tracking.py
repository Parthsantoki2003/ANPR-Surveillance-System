"""Association and lifecycle regression tests against real Supervision ByteTrack."""

import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import supervision as sv

from backend.utils.anpr_tracking import CameraTrackers

EMPTY = np.empty((0, 6), dtype=float)
FRAME = (100, 200)


def detection(score=0.9, x=10, class_id=2):
    return np.array([[x, 10, x + 30, 40, score, class_id]], dtype=float)


class CameraTrackersTests(unittest.TestCase):
    def test_real_bytetrack_and_observed_record_contract(self):
        manager = CameraTrackers()
        records, lost = manager.update("a", detection(), FRAME)
        self.assertIsInstance(manager._cameras["a"].tracker, sv.ByteTrack)
        self.assertEqual(lost, set())
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(
            set(record),
            {
                "track_id", "bbox", "confidence", "class_id", "consecutive",
                "age", "tentative",
            },
        )
        self.assertIs(type(record["track_id"]), int)
        self.assertIs(type(record["confidence"]), float)
        self.assertIs(type(record["class_id"]), int)
        self.assertIs(type(record["bbox"]), tuple)
        self.assertTrue(all(type(coordinate) is int for coordinate in record["bbox"]))
        self.assertEqual(record["bbox"], (10, 10, 40, 40))
        self.assertEqual((record["age"], record["consecutive"]), (1, 1))
        self.assertFalse(record["tentative"])
        second, lost = manager.update("a", detection(x=12), FRAME)
        self.assertEqual(second[0]["track_id"], record["track_id"])
        self.assertEqual((second[0]["age"], second[0]["consecutive"]), (2, 2))
        self.assertEqual(lost, set())

    def test_recall_threshold_activates_medium_confidence_vehicles(self):
        """A configurable .25 activation threshold admits boxes rejected at .5."""
        low_recall = CameraTrackers(track_threshold=0.5)
        balanced_recall = CameraTrackers(track_threshold=0.25)
        candidate = detection(score=0.35)
        self.assertEqual(low_recall.update("cam", candidate, FRAME), ([], set()))
        tracks, lost = balanced_recall.update("cam", candidate, FRAME)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["confidence"], 0.35)
        self.assertEqual(lost, set())

    def test_new_unconfirmed_track_is_visible_before_confirmation(self):
        """A one-frame flyby is visible immediately and keeps its ID on confirmation."""
        manager = CameraTrackers(track_threshold=0.0)
        first, _ = manager.update("cam", detection(score=.95, x=10), FRAME)
        self.assertEqual(len(first), 1)
        previous_id = first[0]["track_id"]
        rows = np.array([
            [10, 10, 40, 40, .95, 2],
            [120, 10, 150, 40, .9, 2],
        ], dtype=float)
        second, lost = manager.update("cam", rows, FRAME)
        self.assertEqual(lost, set())
        self.assertEqual(len(second), 2)
        tentative = next(track for track in second if track["track_id"] != previous_id)
        self.assertTrue(tentative["tentative"])
        tentative_id = tentative["track_id"]
        confirmed, lost = manager.update("cam", rows, FRAME)
        self.assertEqual(lost, set())
        now_confirmed = next(track for track in confirmed if track["track_id"] == tentative_id)
        self.assertFalse(now_confirmed["tentative"])
        self.assertEqual(now_confirmed["consecutive"], 2)

    def test_low_confidence_second_pass_keeps_identity(self):
        manager = CameraTrackers()
        first, _ = manager.update("a", detection(), FRAME)
        for step, score in enumerate((0.3, 0.11, 0.95), start=2):
            records, lost = manager.update("a", detection(score=score), FRAME)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["track_id"], first[0]["track_id"])
            self.assertAlmostEqual(records[0]["confidence"], score)
            self.assertEqual(records[0]["consecutive"], step)
            self.assertEqual(lost, set())
        self.assertEqual(
            manager.update("other", detection(score=0.3), FRAME), ([], set())
        )

    def test_empty_updates_retire_on_31st_missing_update(self):
        manager = CameraTrackers()
        records, _ = manager.update("a", detection(), FRAME)
        identity = records[0]["track_id"]
        for _ in range(30):
            self.assertEqual(manager.update("a", EMPTY, FRAME), ([], set()))
            self.assertEqual(manager.active_ids("a"), {identity})
        self.assertEqual(manager.update("a", EMPTY, FRAME), ([], {identity}))
        self.assertEqual(manager.active_ids("a"), set())
        self.assertEqual(manager._cameras["a"].records, {})
        self.assertEqual(manager._cameras["a"].tracker.lost_tracks, [])
        self.assertEqual(manager.update("a", EMPTY, FRAME), ([], set()))

    def test_expired_track_does_not_resurrect(self):
        manager = CameraTrackers(track_buffer=1)
        first, _ = manager.update("a", detection(), FRAME)
        manager.update("a", EMPTY, FRAME)
        _, lost = manager.update("a", EMPTY, FRAME)
        self.assertEqual(lost, {first[0]["track_id"]})
        manager.update("a", detection(), FRAME)
        records, _ = manager.update("a", detection(), FRAME)
        self.assertNotEqual(records[0]["track_id"], first[0]["track_id"])
        self.assertEqual(records[0]["age"], 2)
        self.assertEqual(records[0]["consecutive"], 2)
        self.assertFalse(records[0]["tentative"])

    def test_gap_resets_consecutive_but_preserves_age_and_id(self):
        manager = CameraTrackers()
        first, _ = manager.update("a", detection(), FRAME)
        manager.update("a", detection(), FRAME)
        manager.update("a", EMPTY, FRAME)
        manager.update("a", EMPTY, FRAME)
        records, lost = manager.update("a", detection(), FRAME)
        self.assertEqual(records[0]["track_id"], first[0]["track_id"])
        self.assertEqual((records[0]["consecutive"], records[0]["age"]), (1, 5))
        self.assertEqual(lost, set())
        records, _ = manager.update("a", detection(), FRAME)
        self.assertEqual((records[0]["consecutive"], records[0]["age"]), (2, 6))

    def test_camera_isolation_resets_and_global_id_uniqueness(self):
        manager = CameraTrackers()
        a, _ = manager.update("a", detection(), FRAME)
        b, _ = manager.update("b", detection(), FRAME)
        aid, bid = a[0]["track_id"], b[0]["track_id"]
        self.assertNotEqual(aid, bid)
        for _ in range(31):
            manager.update("a", EMPTY, FRAME)
        self.assertEqual(manager.active_ids("b"), {bid})
        self.assertEqual(manager.reset("b"), {bid})
        b, _ = manager.update("b", detection(), FRAME)
        new_id = b[0]["track_id"]
        self.assertNotIn(new_id, {aid, bid})
        self.assertEqual(manager.reset(), {new_id})
        self.assertEqual(manager.reset("unknown"), set())
        self.assertEqual(manager.active_ids("unknown"), set())
        self.assertEqual(manager.reset(), set())
        fresh, _ = CameraTrackers().update("a", detection(), FRAME)
        self.assertNotIn(fresh[0]["track_id"], {aid, bid, new_id})

    def test_reset_returns_buffered_ids_and_snapshots_are_independent(self):
        manager = CameraTrackers()
        records, _ = manager.update("a", detection(), FRAME)
        identity = records[0]["track_id"]
        snapshot = manager.active_ids("a")
        snapshot.clear()
        manager.update("a", EMPTY, FRAME)
        self.assertEqual(manager.reset("a"), {identity})
        self.assertEqual(manager.active_ids("a"), set())

    def test_clips_pixel_coordinates_and_rejects_invalid_rows(self):
        manager = CameraTrackers()
        rows = np.array(
            [
                [-5.2, 10.8, 205.1, 105, 0.9, 3],
                [np.nan, 0, 30, 30, 0.9, 2],
                [0, 0, np.inf, 30, 0.9, 2],
                [40, 0, 10, 30, 0.9, 2],
                [200, 0, 220, 30, 0.9, 2],
                [0, 0, 30, 0, 0.9, 2],
                [0, 0, 30, 30, 1.1, 2],
                [0, 0, 30, 30, -0.1, 2],
                [0, 0, 30, 30, 0.9, 1.5],
                [0, 0, 30, 30, 0.9, -1],
                [0, 0, 30, 30, 0.9, np.inf],
            ]
        )
        original = rows.copy()
        records, _ = manager.update("a", rows, FRAME)
        np.testing.assert_equal(rows, original)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["bbox"], (0, 10, 200, 100))
        self.assertEqual(records[0]["class_id"], 3)
        x1, y1, x2, y2 = records[0]["bbox"]
        self.assertEqual(np.zeros(FRAME)[y1:y2, x1:x2].shape, (90, 200))

    def test_invalid_shapes_do_not_allocate_or_advance_camera(self):
        manager = CameraTrackers()
        for rows, shape in (
            (np.empty(0), FRAME),
            (np.empty((0, 5)), FRAME),
            (EMPTY, (0, 100)),
            (EMPTY, (100, 200, 3)),
            (EMPTY, (100.5, 200)),
        ):
            with (
                self.subTest(shape=shape, rows=rows.shape),
                self.assertRaises(ValueError),
            ):
                manager.update("a", rows, shape)
        self.assertEqual(manager._cameras, {})
        manager.update("a", detection(), FRAME)
        with self.assertRaises(ValueError):
            manager.update("a", EMPTY, (-1, 10))
        records, _ = manager.update("a", detection(), FRAME)
        self.assertEqual(records[0]["age"], 2)

    def test_capacity_requires_explicit_reset_not_eviction(self):
        manager = CameraTrackers(max_cameras=2)
        a, _ = manager.update("a", detection(), FRAME)
        manager.update("b", EMPTY, FRAME)
        with self.assertRaises(ValueError):
            manager.update("c", detection(), FRAME)
        self.assertEqual(manager.active_ids("a"), {a[0]["track_id"]})
        manager.reset("b")
        records, _ = manager.update("c", detection(), FRAME)
        self.assertEqual(len(records), 1)

    def test_bounds_detections_by_highest_score_and_logs(self):
        manager = CameraTrackers(max_detections=2)
        rows = np.concatenate(
            [detection(0.7, 10, 1), detection(0.95, 70, 2), detection(0.8, 130, 3)]
        )
        with self.assertLogs("backend.utils.anpr_tracking", level="WARNING"):
            records, _ = manager.update("a", rows, FRAME)
        self.assertEqual({record["class_id"] for record in records}, {2, 3})
        self.assertEqual(len(manager.active_ids("a")), 2)
        self.assertEqual(len(manager._cameras["a"].tracker.tracked_tracks), 2)

    def test_default_camera_and_detection_limits(self):
        manager = CameraTrackers()
        for i in range(64):
            manager.update(str(i), EMPTY, FRAME)
        with self.assertRaises(ValueError):
            manager.update("overflow", EMPTY, FRAME)
        manager.reset()
        rows = np.array([[i * 40, 0, i * 40 + 20, 20, 0.9, i] for i in range(101)])
        with self.assertLogs("backend.utils.anpr_tracking", level="WARNING"):
            records, _ = manager.update("a", rows, (100, 5000))
        self.assertEqual(len(records), 100)
        self.assertEqual({r["class_id"] for r in records}, set(range(100)))

    def test_mapping_storage_is_bounded_during_churn(self):
        manager = CameraTrackers(track_buffer=1)
        identities = set()
        for _ in range(15):
            manager.update("a", detection(), FRAME)
            records, _ = manager.update("a", detection(), FRAME)
            identity = records[0]["track_id"]
            self.assertNotIn(identity, identities)
            identities.add(identity)
            self.assertEqual(len(manager._cameras["a"].records), 1)
            manager.update("a", EMPTY, FRAME)
            manager.update("a", EMPTY, FRAME)
            self.assertEqual(manager._cameras["a"].records, {})
            tracker = manager._cameras["a"].tracker
            self.assertEqual(len(tracker.tracked_tracks) + len(tracker.lost_tracks), 0)
            self.assertLessEqual(len(tracker.removed_tracks), 1)

    def test_thread_safe_updates_and_process_wide_ids(self):
        manager = CameraTrackers()
        manager.update("a", detection(), FRAME)
        with ThreadPoolExecutor(max_workers=4) as pool:
            updates = list(
                pool.map(lambda _: manager.update("a", detection(), FRAME), range(16))
            )
            ids = list(
                pool.map(
                    lambda _: CameraTrackers().update("a", detection(), FRAME)[0][0][
                        "track_id"
                    ],
                    range(16),
                )
            )
        self.assertEqual({rows[0]["age"] for rows, _ in updates}, set(range(2, 18)))
        self.assertTrue(
            all(rows[0]["consecutive"] == rows[0]["age"] for rows, _ in updates)
        )
        self.assertEqual(len(set(ids)), 16)

    def test_configuration_validation_and_zero_buffer(self):
        for kwargs in (
            {"track_buffer": -1},
            {"track_buffer": 1.5},
            {"max_cameras": 0},
            {"max_detections": 0},
            {"track_threshold": float("nan")},
            {"match_threshold": 1.1},
            {"max_cameras": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CameraTrackers(**kwargs)
        manager = CameraTrackers(track_buffer=0)
        records, _ = manager.update("a", detection(), FRAME)
        self.assertEqual(
            manager.update("a", EMPTY, FRAME), ([], {records[0]["track_id"]})
        )


if __name__ == "__main__":
    unittest.main()
