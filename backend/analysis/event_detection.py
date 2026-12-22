import cv2
import numpy as np
import time
from datetime import datetime


ANIMAL_CLASSES = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
}
RESTRICTED_CLASSES = {"person"} | ANIMAL_CLASSES


class EventDetector:

    def __init__(
        self,
        zone_cooldown=10.0,
        min_person_conf=0.45,
        min_animal_conf=0.55,
    ):
        self.previous_event = None
        self.last_event_time = 0
        self.cooldown = 5
        self.zone_cooldown = zone_cooldown
        self.min_person_conf = min_person_conf
        self.min_animal_conf = min_animal_conf

        # Track each entity's zone state, confirmation streak, and cooldowns
        self.zone_states = {}
        self.zone_streaks = {}
        self.zone_alert_times = {}
        self.zone_type_alert_times = {}
        self.last_seen_times = {}

    def reset_zone_states(self):
        self.zone_states.clear()
        self.zone_streaks.clear()
        self.zone_alert_times.clear()
        self.zone_type_alert_times.clear()
        self.last_seen_times.clear()

    def detect_events(self, results, motion_percentage, is_motion):

        events = []
        detected_objects = set()

        if results.boxes is not None:
            for class_id in results.boxes.cls:
                name = results.names[int(class_id)]
                detected_objects.add(name)

        if is_motion and detected_objects:
            description = "Motion detected: " + ", ".join(
                sorted(detected_objects)
            )
        elif is_motion:
            description = "Motion detected"
        elif detected_objects:
            description = "Objects present: " + ", ".join(
                sorted(detected_objects)
            )
        else:
            description = "Scene idle"

        current_time = time.time()

        if (
            description != self.previous_event
            or current_time - self.last_event_time >= self.cooldown
        ):

            event = {
                "timestamp": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "description": description,
                "motion_percentage": round(motion_percentage, 2),
                "objects": sorted(detected_objects)
            }

            events.append(event)

            self.previous_event = description
            self.last_event_time = current_time

        return events

    @staticmethod
    def _zone_polygon(zone, frame_shape=None, normalized=False):
        raw_points = zone.get("points", [])
        if len(raw_points) < 3:
            return None
        if normalized and frame_shape is not None:
            height, width = frame_shape[:2]
            pts = [
                (round(float(px) * width), round(float(py) * height))
                for px, py in raw_points
            ]
            return np.array(pts, dtype=np.int32)
        return np.array(raw_points, dtype=np.int32)

    @staticmethod
    def _entity_inside_polygon(polygon, x1, y1, x2, y2):
        # Check bottom-center (feet/paws) and box center for robust detection
        foot_pt = (float((x1 + x2) / 2.0), float(y2))
        center_pt = (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0))
        return (
            cv2.pointPolygonTest(polygon, foot_pt, False) >= 0
            or cv2.pointPolygonTest(polygon, center_pt, False) >= 0
        )

    # -----------------------------------
    # UNAUTHORIZED ENTRY DETECTION (PERSON & ANIMAL)
    # -----------------------------------

    def detect_unauthorized_entry(
        self,
        results,
        zones,
        include_animals=True,
        normalized_zones=False,
        frame_shape=None,
        alert_if_already_inside=False,
        return_active=False,
        current_time=None,
        confirm_frames=1,
        zone_type_cooldown=0.0,
    ):
        unauthorized_events = []
        active_intrusions = []

        if not zones or results is None or results.boxes is None or results.boxes.id is None:
            return (active_intrusions, unauthorized_events) if return_active else unauthorized_events

        now = time.monotonic() if current_time is None else current_time
        boxes = results.boxes.xyxy.cpu().numpy()
        track_ids = results.boxes.id.cpu().numpy().astype(int)
        classes = results.boxes.cls.cpu().numpy().astype(int)
        conf_attr = getattr(results.boxes, "conf", None)
        confs = (
            conf_attr.cpu().numpy()
            if conf_attr is not None
            else [1.0] * len(track_ids)
        )

        allowed_classes = RESTRICTED_CLASSES if include_animals else {"person"}
        seen_keys = set()

        for box, track_id, class_id, conf in zip(boxes, track_ids, classes, confs):
            class_name = str(results.names[class_id]).lower()
            if class_name not in allowed_classes:
                continue

            entity_type = "person" if class_name == "person" else "animal"
            min_conf = self.min_animal_conf if entity_type == "animal" else self.min_person_conf
            if float(conf) < min_conf:
                continue

            required_frames = max(
                int(confirm_frames),
                4 if (entity_type == "animal" and confirm_frames > 1) else 1,
            )
            x1, y1, x2, y2 = (float(v) for v in box)

            for zone in zones:
                zone_name = zone["name"]
                polygon = self._zone_polygon(
                    zone,
                    frame_shape=frame_shape,
                    normalized=normalized_zones,
                )
                if polygon is None:
                    continue

                inside = self._entity_inside_polygon(polygon, x1, y1, x2, y2)
                state_key = (int(track_id), zone_name)
                seen_keys.add(state_key)
                self.last_seen_times[state_key] = now

                if inside:
                    streak = self.zone_streaks.get(state_key, 0) + 1
                    self.zone_streaks[state_key] = streak
                    if streak >= required_frames:
                        active_intrusions.append({
                            "track_id": int(track_id),
                            "class_name": class_name,
                            "entity_type": entity_type,
                            "confidence": round(float(conf), 2),
                            "zone": zone_name,
                            "bbox": (int(x1), int(y1), int(x2), int(y2)),
                        })
                else:
                    self.zone_streaks[state_key] = 0

                if state_key not in self.zone_states:
                    if not inside:
                        self.zone_states[state_key] = False
                        continue
                    if not alert_if_already_inside:
                        self.zone_states[state_key] = True
                        continue
                    if self.zone_streaks.get(state_key, 0) < required_frames:
                        continue
                    previous_inside = False
                else:
                    previous_inside = self.zone_states[state_key]
                    if inside and self.zone_streaks.get(state_key, 0) < required_frames:
                        continue

                if not previous_inside and inside:
                    last_track_alert = self.zone_alert_times.get(state_key)
                    type_key = (zone_name, entity_type)
                    last_type_alert = self.zone_type_alert_times.get(type_key)

                    track_ready = (
                        last_track_alert is None
                        or (now - last_track_alert) >= self.zone_cooldown
                    )
                    type_ready = (
                        zone_type_cooldown <= 0.0
                        or last_type_alert is None
                        or (now - last_type_alert) >= zone_type_cooldown
                    )
                    if track_ready and type_ready:
                        self.zone_alert_times[state_key] = now
                        self.zone_type_alert_times[type_key] = now
                        event_label = (
                            f"Unauthorized Entry ({class_name.title()})"
                            if entity_type == "animal"
                            else "Unauthorized Entry"
                        )
                        unauthorized_events.append({
                            "event": event_label,
                            "entity_type": entity_type,
                            "class_name": class_name,
                            "confidence": round(float(conf), 2),
                            "person_id": int(track_id),
                            "track_id": int(track_id),
                            "zone": zone_name,
                            "bbox": (int(x1), int(y1), int(x2), int(y2)),
                            "timestamp": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                        })

                self.zone_states[state_key] = inside

        # Clean up stale entity tracking states older than 10 seconds
        stale_keys = [
            key
            for key, last_seen in self.last_seen_times.items()
            if key not in seen_keys and (now - last_seen) > 10.0
        ]
        for key in stale_keys:
            self.last_seen_times.pop(key, None)
            self.zone_states.pop(key, None)
            self.zone_streaks.pop(key, None)

        if return_active:
            return active_intrusions, unauthorized_events
        return unauthorized_events

    @staticmethod
    def draw_unauthorized_intrusions(frame, intrusions):
        """Highlight persons and animals currently inside restricted zones."""
        for item in intrusions:
            x1, y1, x2, y2 = item["bbox"]
            is_animal = item["entity_type"] == "animal"
            color = (220, 60, 180) if is_animal else (0, 0, 255)
            label = (
                f"UNAUTHORIZED {item['class_name'].upper()} #{item['track_id']}"
            )
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            top = max(th + 8, y1)
            cv2.rectangle(frame, (x1, top - th - 8), (x1 + tw + 10, top), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 5, top - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
