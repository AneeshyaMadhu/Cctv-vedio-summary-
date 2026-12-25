import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import cv2

from backend.summarization.segment_generator import SegmentGenerator


class SegmentGeneratorTests(unittest.TestCase):
    def test_important_event_clip_and_report_are_written_when_session_closes(self):
        with tempfile.TemporaryDirectory() as output_directory:
            results = []
            generator = SegmentGenerator(
                output_directory,
                interval_hours=1,
                on_result=results.append,
                video_fps=5,
            )
            start = datetime.now()
            generator.start(monotonic_now=100, wall_time=start)
            now = datetime.now()
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            generator.process_frame(
                frame,
                True,
                now,
                ["ACCIDENT (MAJOR): Vehicle-to-Vehicle Collision"],
                monotonic_now=101,
            )
            generator.process_frame(
                frame,
                True,
                now,
                [],
                monotonic_now=102,
            )
            generator.close(
                wait=True,
                monotonic_now=103,
                wall_time=start + timedelta(seconds=3),
            )

            reports = list(Path(output_directory).glob("summary_*.txt"))
            videos = list(Path(output_directory).glob("summary_*.mp4"))
            self.assertEqual(len(reports), 1)
            self.assertEqual(len(videos), 1)
            self.assertIn("ACCIDENT", reports[0].read_text(encoding="utf-8"))
            self.assertTrue(videos[0].stat().st_size > 0)
            self.assertEqual(results[0]["type"], "interval")

    def test_motion_and_idle_frames_do_not_create_a_clip_or_report(self):
        with tempfile.TemporaryDirectory() as output_directory:
            generator = SegmentGenerator(
                output_directory,
                interval_hours=1,
                video_fps=5,
            )
            generator.start()
            now = datetime.now()
            frame = np.zeros((48, 64, 3), dtype=np.uint8)

            generator.process_frame(frame, True, now, ["Motion detected"])
            generator.process_frame(frame, False, now, ["Scene clear"])
            generator.close(wait=True)

            self.assertEqual(
                list(Path(output_directory).glob("summary_*.txt")),
                [],
            )
            self.assertEqual(
                list(Path(output_directory).glob("summary_*.mp4")),
                [],
            )

    def test_all_required_event_types_trigger_a_clip(self):
        event_descriptions = (
            "ACCIDENT (MAJOR): Vehicle-to-Vehicle Collision",
            "Unauthorized person entered Restricted Zone 1",
            "Illegal parking: car in No Parking Zone 1 for 15s",
            "Group forming: 3 people for 5.0s",
        )

        for event_description in event_descriptions:
            with self.subTest(event_description=event_description):
                with tempfile.TemporaryDirectory() as output_directory:
                    generator = SegmentGenerator(
                        output_directory,
                        interval_hours=1,
                        video_fps=5,
                    )
                    start = datetime.now()
                    generator.start(monotonic_now=100, wall_time=start)
                    frame = np.zeros((48, 64, 3), dtype=np.uint8)
                    generator.process_frame(
                        frame,
                        False,
                        start,
                        [event_description],
                        monotonic_now=101,
                    )
                    generator.close(
                        wait=True,
                        monotonic_now=102,
                        wall_time=start + timedelta(seconds=2),
                    )

                    self.assertEqual(
                        len(list(Path(output_directory).glob("summary_*.mp4"))),
                        1,
                    )

    def test_clip_contains_pre_event_and_post_event_frames(self):
        with tempfile.TemporaryDirectory() as output_directory:
            generator = SegmentGenerator(
                output_directory,
                interval_hours=1,
                video_fps=5,
                pre_event_seconds=2,
                post_event_seconds=2,
            )
            start = datetime.now()
            generator.start(monotonic_now=100, wall_time=start)

            for frame_index in range(10):
                frame = np.full(
                    (48, 64, 3),
                    frame_index,
                    dtype=np.uint8,
                )
                event = (
                    ["ACCIDENT (MAJOR): Vehicle-to-Vehicle Collision"]
                    if frame_index == 5
                    else []
                )
                generator.process_frame(
                    frame,
                    False,
                    start + timedelta(seconds=frame_index / 5),
                    event,
                    monotonic_now=100 + frame_index / 5,
                )

            generator.close(
                wait=True,
                monotonic_now=102,
                wall_time=start + timedelta(seconds=2),
            )

            videos = list(Path(output_directory).glob("summary_*.mp4"))
            self.assertEqual(len(videos), 1)
            capture = cv2.VideoCapture(str(videos[0]))
            frame_count = 0
            while capture.read()[0]:
                frame_count += 1
            capture.release()
            self.assertGreaterEqual(frame_count, 10)

    def test_interval_summary_is_generated_at_configured_hour_boundary(self):
        with tempfile.TemporaryDirectory() as output_directory:
            generator = SegmentGenerator(output_directory, interval_hours=1)
            start = datetime(2026, 1, 1, 8, 0, 0)
            generator.start(monotonic_now=100, wall_time=start)
            generator.process_frame(
                np.zeros((16, 16, 3), dtype=np.uint8),
                False,
                start + timedelta(hours=1),
                monotonic_now=3700,
            )
            generator.close(
                wait=True,
                monotonic_now=3701,
                wall_time=start + timedelta(hours=1, seconds=1),
            )

            reports = list(Path(output_directory).glob("summary_*.txt"))
            self.assertEqual(len(reports), 1)

    def test_daily_merge_is_created_after_24_hour_cycle(self):
        with tempfile.TemporaryDirectory() as output_directory:
            generator = SegmentGenerator(output_directory, interval_hours=1)
            start = datetime(2026, 1, 1, 8, 0, 0)
            generator.start(monotonic_now=100, wall_time=start)
            generator.process_frame(
                np.zeros((16, 16, 3), dtype=np.uint8),
                False,
                start + timedelta(hours=24),
                monotonic_now=100 + 24 * 3600,
            )
            generator.close(
                wait=True,
                monotonic_now=101 + 24 * 3600,
                wall_time=start + timedelta(hours=24, seconds=1),
            )

            daily_reports = list(Path(output_directory).glob("daily_summary_*.txt"))
            interval_reports = list(Path(output_directory).glob("summary_*.txt"))
            self.assertEqual(len(daily_reports), 1)
            self.assertEqual(len(interval_reports), 24)
            self.assertEqual(
                daily_reports[0].read_text(encoding="utf-8").count("CCTV interval summary"),
                24,
            )


if __name__ == "__main__":
    unittest.main()
