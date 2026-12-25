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
    """detections: list of (track_id, class_id, box) or (track_id, class_id, box, conf)."""
    names = names or {0: "person", 2: "car", 3: "motorcycle", 16: "dog"}
    if not detections:
        return SimpleNamespace(boxes=None, names=names)
    confs = [d[3] if len(d) > 3 else 0.9 for d in detections]
    return SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=_FakeTensor([d[2] for d in detections]),
            id=_FakeTensor([d[0] for d in detections]),
            cls=_FakeTensor([d[1] for d in detections]),
            conf=_FakeTensor(confs),
        ),
        names=names,
    )


class AccidentDetectorTests(unittest.TestCase):
    def test_fine_tuned_visual_detection_confirms_without_tracking_pair(self):
        detector = AccidentDetector(cooldown_seconds=10.0)
        visual = [{
            "bbox": [100, 100, 220, 220],
            "confidence": 0.37,
        }]

        _, first_events = detector.update(
            None,
            frame_shape=(480, 640, 3),
            current_time=1.0,
            visual_accidents=visual,
        )
        _, second_events = detector.update(
            None,
            frame_shape=(480, 640, 3),
            current_time=1.2,
            visual_accidents=visual,
        )

        self.assertEqual(first_events, [])
        self.assertEqual(len(second_events), 1)
        self.assertEqual(
            second_events[0]["accident_type"],
            "Fine-Tuned Visual Accident",
        )
        self.assertEqual(second_events[0]["confidence"], 0.45)

    def test_detects_vehicle_collision_after_sudden_stop(self):
        detector = AccidentDetector(overlap_hold_seconds=0.3, cooldown_seconds=10.0)
        frame_shape = (480, 640, 3)

        for i in range(4):
            t = i * 0.2
            res = _make_results([
                (1, 2, [50 + i * 28, 200, 150 + i * 28, 280], 0.85),
                (2, 2, [280 - i * 28, 200, 380 - i * 28, 280], 0.85),
            ])
            _, events = detector.update(res, motion_percentage=5.0, frame_shape=frame_shape, current_time=t)
            self.assertEqual(events, [])

        impact = _make_results([
            (1, 2, [150, 200, 250, 280], 0.85),
            (2, 2, [190, 200, 290, 280], 0.85),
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
                (1, 2, [60 + i * 35, 200, 170 + i * 35, 290], 0.82),
                (9, 0, [210, 180, 250, 300], 0.82),
            ])
            _, ev = detector.update(res, motion_percentage=4.0, frame_shape=frame_shape, current_time=i * 0.2)
            all_events.extend(ev)

        hit = _make_results([
            (1, 2, [170, 200, 280, 290], 0.82),
            (9, 0, [210, 220, 295, 280], 0.80),
        ])
        for t, m in ((0.8, 15.0), (1.2, 12.0)):
            _, ev = detector.update(hit, motion_percentage=m, frame_shape=frame_shape, current_time=t)
            all_events.extend(ev)
        self.assertTrue(any(e["accident_type"] == "Vehicle-Person Impact" for e in all_events))

    def test_ignores_low_confidence_phantom_vehicle_person_overlap(self):
        detector = AccidentDetector(overlap_hold_seconds=0.2)
        frame_shape = (480, 640, 3)
        for i in range(6):
            res = _make_results([
                (1, 2, [120, 180, 280, 320], 0.30),  # low-confidence hallucinated car
                (2, 0, [140, 150, 260, 420], 0.88),
            ])
            _, ev = detector.update(res, motion_percentage=20.0, frame_shape=frame_shape, current_time=i * 0.3)
            self.assertEqual(ev, [])

    def test_detects_fallen_person_with_upright_history_and_collapse(self):
        detector = AccidentDetector(fall_confirm_seconds=1.5)
        frame_shape = (480, 640, 3)

        # Person clearly upright for 2 frames
        upright = _make_results([(5, 0, [100, 100, 145, 240], 0.9)])
        detector.update(upright, frame_shape=frame_shape, current_time=0.0)
        detector.update(upright, frame_shape=frame_shape, current_time=0.4)

        # Person collapses horizontally (not touching bottom edge)
        fallen = _make_results([(5, 0, [100, 200, 240, 250], 0.88)])
        detector.update(fallen, frame_shape=frame_shape, current_time=1.0)
        _, events = detector.update(fallen, frame_shape=frame_shape, current_time=2.8)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["accident_type"], "Person Fallen")

    def test_ignores_cropped_webcam_person_touching_bottom_edge(self):
        detector = AccidentDetector(fall_confirm_seconds=1.0)
        frame_shape = (480, 640, 3)

        upright = _make_results([(1, 0, [200, 120, 320, 340], 0.9)])
        detector.update(upright, frame_shape=frame_shape, current_time=0.0)
        detector.update(upright, frame_shape=frame_shape, current_time=0.4)

        # Upper body sitting in front of webcam (y2 == 480 touches bottom edge!)
        cropped = _make_results([(1, 0, [120, 250, 440, 480], 0.9)])
        for t in (1.0, 2.0, 3.5, 5.0):
            _, events = detector.update(cropped, frame_shape=frame_shape, current_time=t)
            self.assertEqual(events, [])


class UnauthorizedZoneAnimalTests(unittest.TestCase):
    def test_detects_animal_entering_normalized_restricted_zone(self):
        detector = EventDetector(zone_cooldown=5.0)
        zones = [{
            "name": "Restricted Zone 1",
            "points": [(0.3, 0.3), (0.8, 0.3), (0.8, 0.8), (0.3, 0.8)],
        }]
        frame_shape = (100, 100, 3)

        outside = _make_results([(11, 16, [5, 5, 20, 20], 0.85)])
        _, ev1 = detector.detect_unauthorized_entry(
            outside, zones, include_animals=True, normalized_zones=True,
            frame_shape=frame_shape, return_active=True, current_time=0.0,
        )
        self.assertEqual(ev1, [])

        inside = _make_results([(11, 16, [45, 45, 65, 65], 0.85)])
        active, ev2 = detector.detect_unauthorized_entry(
            inside, zones, include_animals=True, normalized_zones=True,
            frame_shape=frame_shape, return_active=True, current_time=1.0,
        )
        self.assertEqual(len(active), 1)
        self.assertEqual(len(ev2), 1)
        self.assertEqual(ev2[0]["entity_type"], "animal")
        self.assertEqual(ev2[0]["class_name"], "dog")

    def test_rejects_low_confidence_dog_and_single_frame_flicker(self):
        detector = EventDetector(zone_cooldown=5.0)
        zones = [{
            "name": "Restricted Zone 1",
            "points": [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)],
        }]
        frame_shape = (100, 100, 3)

        # Low-confidence dog (0.32 < 0.55) ignored
        low_conf = _make_results([(1, 16, [30, 30, 60, 60], 0.32)])
        _, ev = detector.detect_unauthorized_entry(
            low_conf, zones, normalized_zones=True, frame_shape=frame_shape,
            alert_if_already_inside=True, return_active=True,
            confirm_frames=3, current_time=0.0,
        )
        self.assertEqual(ev, [])

        # High-confidence dog requires 4 consecutive frames when confirm_frames > 1
        high_conf = _make_results([(2, 16, [30, 30, 60, 60], 0.80)])
        for t in (1.0, 1.1, 1.2):
            _, ev = detector.detect_unauthorized_entry(
                high_conf, zones, normalized_zones=True, frame_shape=frame_shape,
                alert_if_already_inside=True, return_active=True,
                confirm_frames=3, current_time=t,
            )
            self.assertEqual(ev, [])
        _, ev = detector.detect_unauthorized_entry(
            high_conf, zones, normalized_zones=True, frame_shape=frame_shape,
            alert_if_already_inside=True, return_active=True,
            confirm_frames=3, current_time=1.3,
        )
        self.assertEqual(len(ev), 1)

    def test_zone_type_cooldown_blocks_track_id_churn_spam(self):
        detector = EventDetector(zone_cooldown=10.0)
        zones = [{
            "name": "Restricted Zone 1",
            "points": [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)],
        }]
        frame_shape = (100, 100, 3)

        events_total = []
        # Person ID churns from 45 -> 50 -> 52 inside the same zone within 5s
        for idx, tid in enumerate((45, 50, 52)):
            res = _make_results([(tid, 0, [30, 30, 60, 80], 0.85)])
            for sub in range(3):
                _, ev = detector.detect_unauthorized_entry(
                    res, zones, normalized_zones=True, frame_shape=frame_shape,
                    alert_if_already_inside=True, return_active=True,
                    confirm_frames=3, zone_type_cooldown=10.0,
                    current_time=idx * 2.0 + sub * 0.1,
                )
                events_total.extend(ev)
        self.assertEqual(len(events_total), 1)


if __name__ == "__main__":
    unittest.main()
