
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self):
        self.model = YOLO("yolo26n.pt")

    def detect_objects(self, frame):
        results = self.model(frame, verbose=False)
        annotated_frame = results[0].plot()

        return annotated_frame, results[0]

    def track_objects(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        annotated_frame = results[0].plot()

        return annotated_frame, results[0]
