
import cv2
import json
import os
import numpy as np

from backend.camera.stream import CameraStream
from backend.detection.yolo_detector import ObjectDetector
from backend.analysis.motion_detection import MotionDetector
from backend.analysis.event_detection import EventDetector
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
firebase = FirebaseManager()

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

        firebase.save_event({
            "camera_id": "camera_01",
            "event_type": "Motion / Activity",
            "description": event["description"],
            "timestamp": event["timestamp"],
            "motion_percentage": event["motion_percentage"],
            "objects": event["objects"],
            "status": "detected"
    })

        # Unauthorized entry detection
        unauthorized_events = (
            event_detector.detect_unauthorized_entry(results, zones)
        )

        for event in unauthorized_events:
                print("\nUNAUTHORIZED ENTRY EVENT:")
                print(event)

                firebase.save_event({
                    "camera_id": "camera_01",
                    "event_type": event["event"],
                    "description": f"Person {event['person_id']} entered {event['zone']}",
                    "person_id": event["person_id"],
                    "zone": event["zone"],
                    "timestamp": event["timestamp"],
                    "status": "detected"
                })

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

        # Mark unauthorized persons in RED
        if results.boxes is not None:

            boxes = results.boxes.xyxy.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)

            for box, class_id in zip(boxes, classes):

                if results.names[class_id] != "person":
                    continue

                x1, y1, x2, y2 = map(int, box)

                # Bottom-centre of person
                foot_x = int((x1 + x2) / 2)
                foot_y = y2

                unauthorized = False

                for zone in zones:

                    polygon = np.array(
                        zone["points"], dtype=np.int32
                    )

                    inside = cv2.pointPolygonTest(
                        polygon,
                        (foot_x, foot_y),
                        False
                    )

                    if inside >= 0:
                        unauthorized = True
                        break

                if unauthorized:

                    # RED bounding box
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        3
                    )

                    # Red warning label
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1 - 30),
                        (x1 + 190, y1),
                        (0, 0, 255),
                        -1
                    )

                    cv2.putText(
                        annotated_frame,
                        "UNAUTHORIZED ENTRY",
                        (x1 + 5, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        2
                    )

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
