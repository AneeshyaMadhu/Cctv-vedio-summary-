
import cv2
import time
from datetime import datetime


class CameraStream:

    def __init__(self, source=0):
        self.source = source
        self.cap = None

    def connect(self):
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            print("Camera connection failed!")
            return False

        print("Camera connected successfully!")
        return True

    def read_frame(self):
        if self.cap is None:
            return None, None

        ret, frame = self.cap.read()

        if not ret:
            return None, None

        timestamp = datetime.now()

        return frame, timestamp

    def release(self):
        if self.cap is not None:
            self.cap.release()
            print("Camera disconnected.")
