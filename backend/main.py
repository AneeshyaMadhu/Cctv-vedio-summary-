
import cv2
import json
import os
import numpy as np

from backend.camera.stream import CameraStream
from backend.detection.yolo_detector import ObjectDetector
from backend.analysis.motion_detection import MotionDetector
from backend.analysis.event_detection import EventDetector, RESTRICTED_CLASSES
from backend.analysis.group_detection import GroupDetector
from backend.analysis.accident_detection import AccidentDetector
from backend.storage.database import GroupDatabase
from backend.storage.firebase_manager import FirebaseManager


# Load restricted zones
ZONE_FILE = "backend/analysis/restricted_zones.json"

if os.path.exists(ZONE_FILE):
    with open(ZONE_FILE, "r") as file:
        zones = json.load(file)
    print(f"{len(zones)} restricted zone(s) loaded.")
else:
    zones = []
    print("No restricted zones found!")


# Initialize modules
camera = CameraStream(source=0)
detector = ObjectDetector()
motion_detector = MotionDetector()
event_detector = EventDetector()
group_detector = GroupDetector()
accident_detector = AccidentDetector()
firebase_manager = FirebaseManager()
group_db = GroupDatabase(firebase_manager=firebase_manager)


if camera.connect():

    print("LIVE CCTV MONITORING STARTED")

    while True:

        frame, timestamp = camera.read_frame()

        if frame is None:
            print("Frame capture failed!")
            break

        # Object detection and tracking
        annotated_frame, results = detector.track_objects(frame)

        # Motion detection
        mask, percentage, is_motion = motion_detector.detect_motion(frame)

        # General event detection
        events = event_detector.detect_events(
            results, percentage, is_motion
        )

        for event in events:
            print("\nNEW EVENT:")
            print(event)

        # Unauthorized entry detection (person and animal)
        active_intrusions, unauthorized_events = (
            event_detector.detect_unauthorized_entry(
                results,
                zones,
                include_animals=True,
                return_active=True,
                confirm_frames=3,
                zone_type_cooldown=10.0,
            )
        )

        for event in unauthorized_events:
            print("\nUNAUTHORIZED ENTRY EVENT:")
            print(event)

        # Accident detection
        active_accidents, accident_events = accident_detector.update(
            results,
            motion_percentage=percentage,
            frame_shape=frame.shape,
        )

        for event in accident_events:
            print("\nACCIDENT EVENT:")
            print(event)

        # Group forming detection
        active_groups, group_events = group_detector.update(results)

        for event in group_events:
            print("\nGROUP FORMING EVENT:")
            print(event)
            group_db.save_group_event(event)

        # Draw restricted zones
        for zone in zones:

            polygon = np.array(
                zone["points"], dtype=np.int32
            )

            cv2.polylines(
                annotated_frame,
                [polygon],
                True,
                (0, 255, 255),
                2
            )

            cv2.putText(
                annotated_frame,
                zone["name"],
                tuple(polygon[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        # Highlight unauthorized persons and animals
        event_detector.draw_unauthorized_intrusions(
            annotated_frame,
            active_intrusions,
        )

        # Highlight detected accidents
        accident_detector.draw_accidents(
            annotated_frame,
            active_accidents,
        )

        # Draw detected groups
        group_detector.draw_groups(annotated_frame, active_groups)

        # Display timestamp and motion status
        status = "MOTION" if is_motion else "NO MOTION"

        cv2.putText(
            annotated_frame,
            timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"{status}: {percentage:.2f}%",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # Display windows
        cv2.imshow("CCTV AI Monitoring", annotated_frame)
        cv2.imshow("Motion Detection", mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


camera.release()
cv2.destroyAllWindows()
