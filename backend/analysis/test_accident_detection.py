import unittest
from types import SimpleNamespace

import numpy as np

from backend.analysis.accident_detection import AccidentDetector
from backend.analysis.event_detection import EventDetector


class _FakeTensor:
    def __init__(self, data):
        self._array = np.array(data, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self._array


def _make_results(detections, names=None):
    names = names or {0: "person", 2: "car", 3: "motorcycle", 16: "dog"}
    if not detections:
        return SimpleNamespace(boxes=None, names=names)
    return SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=_FakeTensor([d[2] for d in detections]),
            id=_FakeTensor([d[0] for d in detections]),
            cls=_FakeTensor([d[1] for d in detections]),
        ),
        names=names,
    )


class AccidentDetectorTests(unittest.TestCase):
    def test_detects_vehicle_collision_after_sudden_stop(self):
        detector = AccidentDetector(overlap_hold_seconds=0.3, cooldown_seconds=10.0)
        frame_shape = (480, 640, 3)

        # Two cars approaching fast
        for i in range(4):
            t = i * 0.2
            res = _make_results([
                (1, 2, [50 + i * 28, 200, 150 + i * 28, 280]),
                (2, 2, [280 - i * 28, 200, 380 - i * 28, 280]),
            ])
            _, events = detector.update(res, motion_percentage=5.0, frame_shape=frame_shape, current_time=t)
            self.assertEqual(events, [])

        # Impact & sudden stop with overlapping boxes
        impact = _make_results([
            (1, 2, [150, 200, 250, 280]),
            (2, 2, [190, 200, 290, 280]),
        ])
        all_events = []
        all_active = []
        for t, m in ((1.0, 22.0), (1.5, 18.0)):
            active, events = detector.update(
                impact, motion_percentage=m, frame_shape=frame_shape, current_time=t
            )
            all_events.extend(events)
            all_active = active
        self.assertEqual(len(all_events), 1)
        self.assertEqual(all_events[0]["accident_type"], "Vehicle Collision")
        self.assertEqual(len(all_active), 1)

    def test_detects_vehicle_person_impact(self):
        detector = AccidentDetector(overlap_hold_seconds=0.25)
        frame_shape = (480, 640, 3)

        all_events = []
        for i in range(3):
            res = _make_results([
                (1, 2, [60 + i * 35, 200, 170 + i * 35, 290]),
                (9, 0, [210, 180, 250, 300]),
            ])
            _, ev = detector.update(res, motion_percentage=4.0, frame_shape=frame_shape, current_time=i * 0.2)
            all_events.extend(ev)

        hit = _make_results([
            (1, 2, [170, 200, 280, 290]),
            (9, 0, [210, 220, 295, 280]),  # fallen aspect ratio
        ])
        for t, m in ((0.8, 15.0), (1.2, 12.0)):
            _, ev = detector.update(hit, motion_percentage=m, frame_shape=frame_shape, current_time=t)
            all_events.extend(ev)
        self.assertTrue(any(e["accident_type"] == "Vehicle-Person Impact" for e in all_events))

    def test_detects_fallen_person(self):
        detector = AccidentDetector(fall_confirm_seconds=1.5)
        frame_shape = (480, 640, 3)

        # Person starts upright
        upright = _make_results([(5, 0, [100, 100, 145, 240])])
        detector.update(upright, frame_shape=frame_shape, current_time=0.0)

        # Person lies horizontally for 2s
        fallen = _make_results([(5, 0, [100, 200, 240, 250])])
        detector.update(fallen, frame_shape=frame_shape, current_time=1.0)
        _, events = detector.update(fallen, frame_shape=frame_shape, current_time=2.8)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["accident_type"], "Person Fallen")


class UnauthorizedZoneAnimalTests(unittest.TestCase):
    def test_detects_animal_entering_normalized_restricted_zone(self):
        detector = EventDetector(zone_cooldown=5.0)
        zones = [{
            "name": "Restricted Zone 1",
            "points": [(0.3, 0.3), (0.8, 0.3), (0.8, 0.8), (0.3, 0.8)],
        }]
        frame_shape = (100, 100, 3)

        outside = _make_results([(11, 16, [5, 5, 20, 20])])
        _, ev1 = detector.detect_unauthorized_entry(
            outside, zones, include_animals=True, normalized_zones=True,
            frame_shape=frame_shape, return_active=True, current_time=0.0,
        )
        self.assertEqual(ev1, [])

        inside = _make_results([(11, 16, [45, 45, 65, 65])])
        active, ev2 = detector.detect_unauthorized_entry(
            inside, zones, include_animals=True, normalized_zones=True,
            frame_shape=frame_shape, return_active=True, current_time=1.0,
        )
        self.assertEqual(len(active), 1)
        self.assertEqual(len(ev2), 1)
        self.assertEqual(ev2[0]["entity_type"], "animal")
        self.assertEqual(ev2[0]["class_name"], "dog")


if __name__ == "__main__":
    unittest.main()
