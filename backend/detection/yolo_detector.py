
from ultralytics import YOLO
from pathlib import Path


class ObjectDetector:

    def __init__(
        self,
        model_path="yolo26n.pt",
        conf=0.45,
        iou=0.50,
        accident_model_path=None,
    ):
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.accident_model = None

        candidate = (
            Path(accident_model_path)
            if accident_model_path
            else Path("models") / "accident_yolo.pt"
        )
        if candidate.is_file():
            self.accident_model = YOLO(str(candidate))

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

    def detect_accident_boxes(self, frame, conf=0.35):
        if self.accident_model is None:
            return []

        results = self.accident_model(
            frame,
            conf=conf,
            imgsz=1280,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None:
            return []

        detections = []
        for box, score in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy(),
        ):
            detections.append({
                "bbox": [float(value) for value in box],
                "confidence": float(score),
            })
        return detections
