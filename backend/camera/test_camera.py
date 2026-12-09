
import cv2
from backend.camera.stream import CameraStream

camera = CameraStream(source=0)

if camera.connect():

    print("Live camera processing started. Press Q to quit.")

    while True:
        frame, timestamp = camera.read_frame()

        if frame is None:
            print("Failed to read frame.")
            break

        # Display timestamp on video
        cv2.putText(
            frame,
            str(timestamp.strftime("%Y-%m-%d %H:%M:%S")),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Live CCTV Stream", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

camera.release()
cv2.destroyAllWindows()
