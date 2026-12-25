import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from backend.summarization.segment_generator import SegmentGenerator


class SegmentGeneratorTests(unittest.TestCase):
    def test_motion_clip_and_report_are_written_when_session_closes(self):
        with tempfile.TemporaryDirectory() as output_directory:
            results = []
            generator = SegmentGenerator(
                output_directory,
                interval_hours=1,
                on_result=results.append,
                video_fps=5,
            )
            generator.start()
            now = datetime.now()
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            generator.process_frame(frame, True, now, ["Motion detected"])
            generator.process_frame(frame, True, now, [])
            generator.close(wait=True)

            reports = list(Path(output_directory).glob("summary_*.txt"))
            videos = list(Path(output_directory).glob("summary_*.mp4"))
            self.assertEqual(len(reports), 1)
            self.assertEqual(len(videos), 1)
            self.assertIn("Motion detected", reports[0].read_text(encoding="utf-8"))
            self.assertTrue(videos[0].stat().st_size > 0)
            self.assertEqual(results[0]["type"], "interval")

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
