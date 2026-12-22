import math
import threading
import time
from datetime import datetime

import cv2
import numpy as np


VEHICLE_CLASSES = {"car", "motorcycle", "motorbike", "bus", "truck", "bicycle"}


class IllegalParkingDetector:
    def __init__(
        self,
        dwell_seconds=15,
        movement_fraction=0.01,
        stale_track_seconds=2.0,
        overlap_threshold=0.30,
    ):
        if dwell_seconds <= 0:
            raise ValueError("dwell_seconds must be greater than zero")
        if movement_fraction <= 0:
            raise ValueError("movement_fraction must be greater than zero")

        self.dwell_seconds = dwell_seconds
        self.movement_fraction = movement_fraction
        self.stale_track_seconds = stale_track_seconds
        self.overlap_threshold = overlap_threshold
        self._tracks = {}
        self._lock = threading.Lock()

    def set_dwell_seconds(self, dwell_seconds):
        if dwell_seconds <= 0:
            raise ValueError("dwell_seconds must be greater than zero")
        with self._lock:
            self.dwell_seconds = dwell_seconds

    @property
    def violating_track_ids(self):
        with self._lock:
            return {
                track_id
                for track_id, state in self._tracks.items()
                if state["alerted"]
            }

    @property
    def active_vehicles(self):
        """Return snapshot of tracked vehicles currently stationary inside a zone."""
        with self._lock:
            now = time.monotonic()
            snapshot = {}
            for track_id, state in self._tracks.items():
                parked_for = max(0.0, state["last_seen"] - state["stationary_since"])
                snapshot[track_id] = {
                    "track_id": track_id,
                    "class_name": state["class_name"],
                    "zone": state["zone"],
                    "parked_for": parked_for,
                    "dwell_seconds": self.dwell_seconds,
                    "alerted": state["alerted"],
                    "bbox": state.get("bbox"),
                }
            return snapshot

    def reset(self):
        with self._lock:
            self._tracks.clear()

    def update(self, vehicles, zones, frame_width, frame_height, now=None):
        with self._lock:
            return self._update(
                vehicles,
                zones,
                frame_width,
                frame_height,
                now,
            )

    def _update(self, vehicles, zones, frame_width, frame_height, now):
        now = time.monotonic() if now is None else now
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame dimensions must be greater than zero")

        movement_threshold = min(frame_width, frame_height) * self.movement_fraction
        events = []
        seen_ids = set()

        for vehicle in vehicles:
            class_name = str(vehicle.get("class_name", "")).lower()
            if class_name not in VEHICLE_CLASSES:
                continue

            track_id = int(vehicle["track_id"])
            center_x, center_y = vehicle["center"]
            bbox = vehicle.get("bbox")
            motion_point = (
                ((float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0)
                if bbox is not None and len(bbox) == 4
                else (center_x, center_y)
            )
            zone = self._find_zone(
                center_x,
                center_y,
                zones,
                frame_width,
                frame_height,
                bbox=bbox,
                overlap_threshold=self.overlap_threshold,
            )
            if zone is None:
                self._tracks.pop(track_id, None)
                continue

            seen_ids.add(track_id)
            state = self._tracks.get(track_id)

            # Re-associate parked vehicle if ByteTrack briefly flipped its track ID
            if state is None:
                reassoc_dist = movement_threshold * 1.6
                for old_id, old_state in list(self._tracks.items()):
                    if (
                        old_id in seen_ids
                        or old_state["zone"] != zone["name"]
                        or now - old_state["last_seen"] > self.stale_track_seconds
                    ):
                        continue
                    ox, oy = old_state["stationary_center"]
                    if math.hypot(motion_point[0] - ox, motion_point[1] - oy) <= reassoc_dist:
                        state = old_state
                        del self._tracks[old_id]
                        self._tracks[track_id] = state
                        break

            if (
                state is None
                or now - state["last_seen"] > self.stale_track_seconds
                or state["zone"] != zone["name"]
            ):
                state = {
                    "stationary_center": motion_point,
                    "zone": zone["name"],
                    "class_name": class_name,
                    "bbox": bbox,
                    "stationary_since": now,
                    "last_seen": now,
                    "alerted": False,
                }
                self._tracks[track_id] = state
            else:
                previous_x, previous_y = state["stationary_center"]
                distance = math.hypot(motion_point[0] - previous_x, motion_point[1] - previous_y)
                if distance > movement_threshold:
                    state["stationary_center"] = motion_point
                    state["stationary_since"] = now
                    state["alerted"] = False

                state["last_seen"] = now
                state["class_name"] = class_name
                if bbox is not None:
                    state["bbox"] = bbox

            parked_for = now - state["stationary_since"]
            if parked_for >= self.dwell_seconds and not state["alerted"]:
                state["alerted"] = True
                event = {
                    "track_id": track_id,
                    "vehicle": state["class_name"],
                    "zone": zone["name"],
                    "duration_seconds": int(parked_for),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                if bbox is not None:
                    event["bbox"] = bbox
                events.append(event)

        for track_id, state in list(self._tracks.items()):
            if (
                track_id not in seen_ids
                and now - state["last_seen"] > self.stale_track_seconds
            ):
                del self._tracks[track_id]

        return events

    @staticmethod
    def _find_zone(
        x,
        y,
        zones,
        frame_width,
        frame_height,
        bbox=None,
        overlap_threshold=0.30,
    ):
        point = (float(x), float(y))
        candidate_points = [point]
        grid_points = []
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = (float(v) for v in bbox)
            box_w = max(0.0, x2 - x1)
            box_h = max(0.0, y2 - y1)
            if box_w > 0 and box_h > 0:
                candidate_points.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
                candidate_points.append(((x1 + x2) / 2.0, y1 + box_h * 0.75))
                for gx in (0.15, 0.35, 0.5, 0.65, 0.85):
                    for gy in (0.2, 0.4, 0.6, 0.8, 0.95):
                        grid_points.append((x1 + box_w * gx, y1 + box_h * gy))

        for zone in zones:
            points = np.asarray(
                [
                    (round(px * frame_width), round(py * frame_height))
                    for px, py in zone["points"]
                ],
                dtype=np.int32,
            )
            if len(points) < 3:
                continue

            for cand in candidate_points:
                if cv2.pointPolygonTest(points, cand, False) >= 0:
                    return zone

            if grid_points:
                inside_count = sum(
                    1
                    for gp in grid_points
                    if cv2.pointPolygonTest(points, gp, False) >= 0
                )
                if inside_count / len(grid_points) >= overlap_threshold:
                    return zone

        return None
