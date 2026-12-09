
import cv2
from backend.analysis.motion_detection import MotionDetector

camera = cv2.VideoCapture(0)
detector = MotionDetector()

if not camera.isOpened():
    print("Cannot access webcam!")
    exit()

print("Motion detection started. Press Q to quit.")

while True:

    ret, frame = camera.read()

    if not ret:
        break

    # Detect motion
    mask, percentage, is_motion = detector.detect_motion(frame)

    # Display motion status
    status = "MOTION DETECTED" if is_motion else "NO MOTION"

    color = (0, 255, 0) if is_motion else (0, 0, 255)

    cv2.putText(
        frame,
        f"{status} ({percentage:.2f}%)",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.imshow("Live Motion Detection", frame)
    cv2.imshow("Motion Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
