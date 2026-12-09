
import cv2
import numpy as np
import time
from datetime import datetime


class EventDetector:

    def __init__(self):
        self.previous_event = None
        self.last_event_time = 0
        self.cooldown = 5

        # Store each person's previous position
        # inside or outside each restricted zone
        self.zone_states = {}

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

    # -----------------------------------
    # UNAUTHORIZED ENTRY DETECTION
    # -----------------------------------

    def detect_unauthorized_entry(self, results, zones):

        unauthorized_events = []

        # Tracking IDs are required
        if results.boxes is None or results.boxes.id is None:
            return unauthorized_events

        boxes = results.boxes.xyxy.cpu().numpy()
        track_ids = results.boxes.id.cpu().numpy().astype(int)
        classes = results.boxes.cls.cpu().numpy().astype(int)

        for box, track_id, class_id in zip(
            boxes, track_ids, classes
        ):

            # Detect persons only
            if results.names[class_id] != "person":
                continue

            x1, y1, x2, y2 = box

            # Use the bottom-centre of the person's bounding box
            foot_x = int((x1 + x2) / 2)
            foot_y = int(y2)

            for zone in zones:

                zone_name = zone["name"]
                polygon = np.array(
                    zone["points"], dtype=np.int32
                )

                # Check whether person is inside the zone
                inside = cv2.pointPolygonTest(
                    polygon,
                    (foot_x, foot_y),
                    False
                ) >= 0

                # Unique key for each person and zone
                state_key = (int(track_id), zone_name)

                # First observation: save position only
                if state_key not in self.zone_states:
                    self.zone_states[state_key] = inside
                    continue

                previous_inside = self.zone_states[state_key]

                # Detect outside-to-inside crossing
                if not previous_inside and inside:

                    unauthorized_events.append({
                        "event": "Unauthorized Entry",
                        "person_id": int(track_id),
                        "zone": zone_name,
                        "timestamp": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    })

                    print(
                        f"UNAUTHORIZED ENTRY: Person {track_id} "
                        f"entered {zone_name}"
                    )

                # Update person's current position
                self.zone_states[state_key] = inside

        return unauthorized_events
