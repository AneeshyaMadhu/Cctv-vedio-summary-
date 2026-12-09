
import cv2


class MotionDetector:

    def __init__(self):
        # Create background subtraction model
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=25,
            detectShadows=False
        )

        self.motion_threshold = 1.5

    def detect_motion(self, frame):

        # Identify changes from the background
        mask = self.background_subtractor.apply(frame)

        # Remove small unwanted noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Calculate percentage of moving pixels
        total_pixels = mask.shape[0] * mask.shape[1]
        moving_pixels = cv2.countNonZero(mask)

        motion_percentage = (moving_pixels / total_pixels) * 100

        # Decide whether motion is present
        is_motion = motion_percentage > self.motion_threshold

        return mask, motion_percentage, is_motion
