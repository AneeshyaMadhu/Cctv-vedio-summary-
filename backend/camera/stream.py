
import cv2
import time
from datetime import datetime


class CameraStream:

    def __init__(self, source=0, loop_video=False):
        self.source = source
        self.loop_video = loop_video
        self.cap = None

    @property
    def is_video_file(self):
        return isinstance(self.source, str) and not self.source.lower().startswith(
            ("rtsp://", "http://", "https://")
        )

    def get_source_fps(self):
        if self.cap is None:
            return 0.0
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return fps if fps > 0 and fps < 240 else 0.0

    def get_progress(self):
        """Return (current_frame, total_frames) for video files, else (0, 0)."""
        if self.cap is None or not self.is_video_file:
            return 0, 0
        current = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return current, total

    def connect(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            print("Camera connection failed!")
            self.cap = None
            return False

        print("Camera connected successfully!")
        return True

    def read_frame(self):
        if self.cap is None:
            return None, None

        ret, frame = self.cap.read()

        if not ret:
            if self.loop_video and self.is_video_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
                if not ret:
                    return None, None
            else:
                return None, None

        timestamp = datetime.now()

        return frame, timestamp

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            print("Camera disconnected.")
