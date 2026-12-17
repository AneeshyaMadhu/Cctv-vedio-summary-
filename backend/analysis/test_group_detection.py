import unittest
from types import SimpleNamespace

import numpy as np

from backend.analysis.group_detection import GroupDetector


class _FakeTensor:
    def __init__(self, data):
        self._array = np.array(data)

    def cpu(self):
        return self

    def numpy(self):
        return self._array


def _make_results(detections):
    """Build a minimal YOLO-like results object from (track_id, class_id, box)."""
    if not detections:
        return SimpleNamespace(boxes=None, names={0: "person", 1: "chair"})

    boxes = _FakeTensor([d[2] for d in detections])
    track_ids = _FakeTensor([d[0] for d in detections])
    classes = _FakeTensor([d[1] for d in detections])
    return SimpleNamespace(
        boxes=SimpleNamespace(xyxy=boxes, id=track_ids, cls=classes),
        names={0: "person", 1: "chair"},
    )


class TestGroupDetector(unittest.TestCase):
    def test_group_forming_after_min_duration(self):
        detector = GroupDetector(
            min_group_size=3,
            distance_threshold=120,
            min_duration=3.0,
            grace_period=1.0,
            cooldown=10.0,
        )

        # Three people standing close together + one unrelated chair + one far person
        frame_data = _make_results([
            (1, 0, [100, 100, 140, 220]),
            (2, 0, [160, 100, 200, 220]),
            (3, 0, [220, 100, 260, 220]),
            (4, 0, [600, 100, 640, 220]),
            (5, 1, [110, 110, 150, 210]),
        ])

        groups, events = detector.update(frame_data, current_time=0.0)
        self.assertEqual(len(groups), 1)
        self.assertFalse(groups[0]["confirmed"])
        self.assertEqual(groups[0]["person_ids"], [1, 2, 3])
        self.assertEqual(events, [])

        # Still under min_duration
        groups, events = detector.update(frame_data, current_time=2.5)
        self.assertFalse(groups[0]["confirmed"])
        self.assertEqual(events, [])

        # Reaches min_duration -> confirmed and event emitted once
        groups, events = detector.update(frame_data, current_time=3.1)
        self.assertTrue(groups[0]["confirmed"])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "Group Forming")
        self.assertEqual(events[0]["person_count"], 3)

        # Within cooldown -> no duplicate event
        groups, events = detector.update(frame_data, current_time=5.0)
        self.assertTrue(groups[0]["confirmed"])
        self.assertEqual(events, [])

    def test_grace_period_preserves_group_across_brief_flicker(self):
        detector = GroupDetector(
            min_group_size=3,
            distance_threshold=120,
            min_duration=3.0,
            grace_period=1.0,
        )

        clustered = _make_results([
            (1, 0, [100, 100, 140, 220]),
            (2, 0, [150, 100, 190, 220]),
            (3, 0, [200, 100, 240, 220]),
        ])
        empty = _make_results([])

        detector.update(clustered, current_time=10.0)
        groups, _ = detector.update(empty, current_time=10.5)
        self.assertEqual(groups, [])

        groups, events = detector.update(clustered, current_time=13.2)
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0]["confirmed"])
        self.assertEqual(len(events), 1)

    def test_dispersed_group_resets_after_grace_period(self):
        detector = GroupDetector(
            min_group_size=3,
            distance_threshold=120,
            min_duration=3.0,
            grace_period=1.0,
        )

        clustered = _make_results([
            (1, 0, [100, 100, 140, 220]),
            (2, 0, [150, 100, 190, 220]),
            (3, 0, [200, 100, 240, 220]),
        ])
        dispersed = _make_results([
            (1, 0, [50, 100, 90, 220]),
            (2, 0, [300, 100, 340, 220]),
            (3, 0, [550, 100, 590, 220]),
        ])

        detector.update(clustered, current_time=0.0)
        detector.update(dispersed, current_time=2.0)

        groups, events = detector.update(clustered, current_time=3.5)
        self.assertEqual(len(groups), 1)
        self.assertFalse(groups[0]["confirmed"])
        self.assertEqual(events, [])

    def test_draw_groups_uses_blue_cyan_when_formed(self):
        detector = GroupDetector()
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        groups = [{
            "group_id": 1,
            "bbox": (50, 60, 200, 240),
            "points": [(70, 240), (130, 240), (180, 240)],
            "person_count": 3,
            "person_ids": [1, 2, 3],
            "duration": 3.5,
            "confirmed": True,
        }]

        detector.draw_groups(frame, groups)
        # Top-left corner of the rectangle should be drawn in blue-cyan BGR (255, 200, 0)
        self.assertEqual(tuple(frame[60, 50].tolist()), (255, 200, 0))


if __name__ == "__main__":
    unittest.main()
