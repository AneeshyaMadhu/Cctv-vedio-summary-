import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.summarization.video_merger import VideoMerger


class VideoMergerTests(unittest.TestCase):
    def test_merges_clips_and_resizes_later_clips_to_first_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clips = []
            for index, (width, height, count) in enumerate(
                ((64, 48, 2), (32, 24, 3))
            ):
                path = root / f"clip_{index}.mp4"
                writer = cv2.VideoWriter(
                    str(path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    5,
                    (width, height),
                )
                self.assertTrue(writer.isOpened())
                for _ in range(count):
                    writer.write(np.zeros((height, width, 3), dtype=np.uint8))
                writer.release()
                clips.append(path)

            output = root / "merged.mp4"
            VideoMerger().merge_videos(clips, output)

            capture = cv2.VideoCapture(str(output))
            frame_count = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                self.assertEqual(frame.shape[:2], (48, 64))
                frame_count += 1
            capture.release()
            self.assertEqual(frame_count, 5)


if __name__ == "__main__":
    unittest.main()
