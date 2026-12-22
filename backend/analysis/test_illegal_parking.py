import unittest

from backend.analysis.illegal_parking import IllegalParkingDetector


class IllegalParkingDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = IllegalParkingDetector(dwell_seconds=15)
        self.zones = [{
            "name": "No Parking",
            "points": [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
        }]
        self.car = {
            "track_id": 7,
            "class_name": "car",
            "center": (50, 50),
        }

    def test_alerts_after_vehicle_stays_in_zone_for_dwell_time(self):
        alerts = []
        for timestamp in range(10, 26):
            alerts = self.detector.update(
                [self.car],
                self.zones,
                100,
                100,
                now=timestamp,
            )

        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["track_id"], 7)
        self.assertEqual(alerts[0]["zone"], "No Parking")
        self.assertEqual(self.detector.violating_track_ids, {7})

    def test_moving_vehicle_restarts_its_dwell_time(self):
        self.detector.update([self.car], self.zones, 100, 100, now=10)
        moved_car = dict(self.car, center=(70, 50))

        for timestamp in range(11, 26):
            self.assertEqual(
                self.detector.update(
                    [moved_car],
                    self.zones,
                    100,
                    100,
                    now=timestamp,
                ),
                [],
            )
        alerts = self.detector.update(
            [moved_car],
            self.zones,
            100,
            100,
            now=26,
        )
        self.assertEqual(len(alerts), 1)

    def test_slow_vehicle_drift_restarts_stationary_timer(self):
        detector = IllegalParkingDetector(
            dwell_seconds=5,
            movement_fraction=0.01,
            stale_track_seconds=2,
        )
        vehicle = dict(self.car, center=(500, 500))
        detector.update([vehicle], self.zones, 1000, 1000, now=0)

        for timestamp in range(1, 4):
            vehicle = dict(vehicle, center=(500 + timestamp * 4, 500))
            self.assertEqual(
                detector.update(
                    [vehicle],
                    self.zones,
                    1000,
                    1000,
                    now=timestamp,
                ),
                [],
            )

        for timestamp in range(4, 8):
            self.assertEqual(
                detector.update(
                    [vehicle],
                    self.zones,
                    1000,
                    1000,
                    now=timestamp,
                ),
                [],
            )
        self.assertEqual(
            len(detector.update([vehicle], self.zones, 1000, 1000, now=8)),
            1,
        )

    def test_vehicle_outside_zone_does_not_alert(self):
        outside_car = dict(self.car, center=(5, 5))

        self.assertEqual(
            self.detector.update([outside_car], self.zones, 100, 100, now=10),
            [],
        )
        self.assertEqual(
            self.detector.update([outside_car], self.zones, 100, 100, now=60),
            [],
        )

    def test_only_vehicle_classes_are_considered(self):
        person = dict(self.car, class_name="person")

        self.assertEqual(
            self.detector.update([person], self.zones, 100, 100, now=10),
            [],
        )

    def test_vehicle_bbox_overlap_detects_parking_even_if_bottom_edge_outside(self):
        # Bottom edge y2=90 is below zone y=80, but bulk of car sits inside zone (20..80)
        vehicle = {
            "track_id": 42,
            "class_name": "car",
            "center": (50, 90),
            "bbox": (30, 35, 70, 90),
        }
        alerts = []
        for ts in range(0, 16):
            alerts = self.detector.update([vehicle], self.zones, 100, 100, now=ts)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["track_id"], 42)
        self.assertIn(42, self.detector.active_vehicles)
        self.assertTrue(self.detector.active_vehicles[42]["alerted"])

    def test_reassociates_parked_vehicle_across_track_id_flip(self):
        detector = IllegalParkingDetector(
            dwell_seconds=10,
            movement_fraction=0.03,
            stale_track_seconds=3.0,
        )
        v1 = {
            "track_id": 7,
            "class_name": "car",
            "center": (50, 60),
            "bbox": (30, 30, 70, 60),
        }
        v2 = {
            "track_id": 99,
            "class_name": "car",
            "center": (51, 61),
            "bbox": (31, 31, 71, 61),
        }
        for ts in range(0, 6):
            self.assertEqual(detector.update([v1], self.zones, 100, 100, now=ts), [])
        # ByteTrack drops ID 7 and creates ID 99 in the exact same spot
        alerts = []
        for ts in range(6, 12):
            alerts.extend(detector.update([v2], self.zones, 100, 100, now=ts))
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["track_id"], 99)


if __name__ == "__main__":
    unittest.main()
