
import cv2
from backend.detection.yolo_detector import ObjectDetector

# Load YOLO model
detector = ObjectDetector()

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

print("YOLO detection started. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Detect objects
    annotated_frame, results = detector.detect_objects(frame)

    # Display output
    cv2.imshow("CCTV Object Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
