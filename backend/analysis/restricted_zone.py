
import cv2
import json
import os


class RestrictedZone:

    def __init__(self):
        self.zones = []
        self.current_points = []
        self.window_name = "Configure Restricted Areas"

    def mouse_callback(self, event, x, y, flags, param):

        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_points.append([x, y])

    def draw_zones(self, frame):

        display = frame.copy()

        # Draw completed zones
        for index, zone in enumerate(self.zones):
            points = zone["points"]
            cv2.polylines(
                display,
                [__import__("numpy").array(points, dtype="int32")],
                True,
                (0, 0, 255),
                2
            )

            cv2.putText(
                display,
                zone["name"],
                tuple(points[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        # Draw current zone points
        for point in self.current_points:
            cv2.circle(display, tuple(point), 5, (0, 255, 0), -1)

        if len(self.current_points) > 1:
            import numpy as np
            cv2.polylines(
                display,
                [np.array(self.current_points, dtype="int32")],
                False,
                (0, 255, 0),
                2
            )

        cv2.putText(
            display,
            "Click: Add point | N: New zone | S: Save | Q: Quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        return display

    def save_zones(self):

        os.makedirs("backend/analysis", exist_ok=True)

        with open(
            "backend/analysis/restricted_zones.json",
            "w"
        ) as file:
            json.dump(self.zones, file, indent=4)

        print("Restricted zones saved successfully!")

    def configure(self, camera_index=0):

        camera = cv2.VideoCapture(camera_index)

        if not camera.isOpened():
            print("Camera connection failed!")
            return

        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(
            self.window_name,
            self.mouse_callback
        )

        print("Click on the video to draw a restricted area.")
        print("Press N to finish a zone and start another.")
        print("Press S to save all zones.")
        print("Press Q to quit.")

        while True:

            ret, frame = camera.read()

            if not ret:
                break

            display = self.draw_zones(frame)

            cv2.imshow(self.window_name, display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("n"):
                if len(self.current_points) >= 3:
                    self.zones.append({
                        "name": f"Restricted Zone {len(self.zones) + 1}",
                        "points": self.current_points.copy()
                    })
                    self.current_points = []
                    print("Zone completed!")

                else:
                    print("A zone needs at least 3 points.")

            elif key == ord("s"):
                self.save_zones()

            elif key == ord("q"):
                break

        camera.release()
        cv2.destroyAllWindows()
