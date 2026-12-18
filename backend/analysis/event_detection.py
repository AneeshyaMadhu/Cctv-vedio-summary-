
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

    def __init__(self, zone_cooldown=10.0):
        self.previous_event = None
        self.last_event_time = 0
        self.cooldown = 5
        self.zone_cooldown = zone_cooldown

        # Store each tracked entity's previous position inside/outside each restricted zone
        self.zone_states = {}
        self.zone_alert_times = {}

    def reset_zone_states(self):
        self.zone_states.clear()
        self.zone_alert_times.clear()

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
    ):
        unauthorized_events = []
        active_intrusions = []

        if not zones or results is None or results.boxes is None or results.boxes.id is None:
            return (active_intrusions, unauthorized_events) if return_active else unauthorized_events

        now = time.monotonic() if current_time is None else current_time
        boxes = results.boxes.xyxy.cpu().numpy()
        track_ids = results.boxes.id.cpu().numpy().astype(int)
        classes = results.boxes.cls.cpu().numpy().astype(int)

        allowed_classes = RESTRICTED_CLASSES if include_animals else {"person"}

        for box, track_id, class_id in zip(boxes, track_ids, classes):
            class_name = str(results.names[class_id]).lower()
            if class_name not in allowed_classes:
                continue

            entity_type = "person" if class_name == "person" else "animal"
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

                if inside:
                    active_intrusions.append({
                        "track_id": int(track_id),
                        "class_name": class_name,
                        "entity_type": entity_type,
                        "zone": zone_name,
                        "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    })

                if state_key not in self.zone_states:
                    self.zone_states[state_key] = inside
                    if not (alert_if_already_inside and inside):
                        continue
                    previous_inside = False
                else:
                    previous_inside = self.zone_states[state_key]

                if not previous_inside and inside:
                    last_alert = self.zone_alert_times.get(state_key)
                    if last_alert is None or (now - last_alert) >= self.zone_cooldown:
                        self.zone_alert_times[state_key] = now
                        event_label = (
                            f"Unauthorized Entry ({class_name.title()})"
                            if entity_type == "animal"
                            else "Unauthorized Entry"
                        )
                        unauthorized_events.append({
                            "event": event_label,
                            "entity_type": entity_type,
                            "class_name": class_name,
                            "person_id": int(track_id),
                            "track_id": int(track_id),
                            "zone": zone_name,
                            "bbox": (int(x1), int(y1), int(x2), int(y2)),
                            "timestamp": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                        })

                self.zone_states[state_key] = inside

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
