
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path="yolo26n.pt", conf=0.45, iou=0.50):
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou

    def detect_objects(self, frame):
        results = self.model(
            frame,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )
        annotated_frame = results[0].plot()

        return annotated_frame, results[0]

    def track_objects(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )

        annotated_frame = results[0].plot()

        return annotated_frame, results[0]
