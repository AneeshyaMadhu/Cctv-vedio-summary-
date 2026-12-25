import queue
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from backend.summarization.video_merger import VideoMerger


class SegmentGenerator:
    IMPORTANT_EVENT_PREFIXES = (
        "accident",
        "unauthorized",
        "illegal parking:",
        "group forming:",
    )

    def __init__(
        self,
        output_directory,
        interval_hours=1,
        daily_merge_enabled=True,
        on_result=None,
        video_fps=10.0,
        pre_event_seconds=10.0,
        post_event_seconds=10.0,
    ):
        if (
            not isinstance(interval_hours, int)
            or isinstance(interval_hours, bool)
            or not 1 <= interval_hours <= 24
        ):
            raise ValueError("interval_hours must be between 1 and 24")
        if not isinstance(daily_merge_enabled, bool):
            raise ValueError("daily_merge_enabled must be true or false")
        if video_fps <= 0:
            raise ValueError("video_fps must be greater than zero")

        self.output_directory = Path(output_directory)
        self.interval_hours = interval_hours
        self.interval_seconds = interval_hours * 3600
        self.daily_merge_enabled = daily_merge_enabled
        self.on_result = on_result
        self.video_fps = video_fps
        self.pre_event_seconds = max(float(pre_event_seconds), 0.0)
        self.post_event_seconds = max(float(post_event_seconds), 0.0)

        self._lock = threading.Lock()
        self._jobs = queue.Queue()
        self._worker = None
        self._active = False
        self._event_writer = None
        self._event_path = None
        self._event_paths = []
        self._events = []
        self._last_motion_at = None
        self._event_started_at = None
        self._frame_buffer = deque(
            maxlen=max(1, int(self.pre_event_seconds * self.video_fps) + 1)
        )
        self._frame_size = None
        self._event_sequence = 0
        self._interval_start_time = None
        self._interval_start_monotonic = None
        self._next_interval_deadline = None
        self._day_start_time = None
        self._day_start_monotonic = None
        self._next_day_deadline = None

    def start(self, monotonic_now=None, wall_time=None):
        with self._lock:
            if self._active:
                raise RuntimeError("summary generator is already running")

            self.output_directory.mkdir(parents=True, exist_ok=True)
            self._active = True
            now = time.monotonic() if monotonic_now is None else monotonic_now
            wall_time = wall_time or datetime.now().astimezone()
            self._interval_start_time = wall_time
            self._interval_start_monotonic = now
            self._day_start_time = wall_time
            self._day_start_monotonic = now
            self._next_interval_deadline = now + self.interval_seconds
            self._next_day_deadline = now + 24 * 3600
            self._worker = threading.Thread(
                target=self._work,
                name="cctv-summary-writer",
                daemon=True,
            )
            self._worker.start()

    def record_event(self, description, timestamp=None):
        with self._lock:
            if not self._active:
                return
            self._events.append({
                "timestamp": (timestamp or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"),
                "description": str(description),
            })

    def process_frame(
        self,
        frame,
        motion_detected,
        timestamp,
        events=(),
        monotonic_now=None,
    ):
        with self._lock:
            if not self._active:
                return

            now = time.monotonic() if monotonic_now is None else monotonic_now
            self._advance_schedule(now)
            self._frame_buffer.append((now, frame.copy()))
            important_events = tuple(
                str(description)
                for description in events
                if str(description).lower().startswith(
                    self.IMPORTANT_EVENT_PREFIXES
                )
            )
            event_triggered = bool(important_events)
            self._events.extend(
                {
                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "description": description,
                }
                for description in important_events
            )

            if event_triggered:
                self._event_started_at = now
                self._ensure_event_writer(frame)
                for _, buffered_frame in self._frame_buffer:
                    self._event_writer.write(buffered_frame)
            elif self._event_writer is not None:
                if now - self._event_started_at <= self.post_event_seconds:
                    self._event_writer.write(frame)
                else:
                    self._close_event_writer()

    def close(self, wait=False, timeout=30, monotonic_now=None, wall_time=None):
        with self._lock:
            if not self._active:
                return

            now = time.monotonic() if monotonic_now is None else monotonic_now
            wall_time = wall_time or datetime.now().astimezone()
            self._advance_schedule(now)
            self._close_event_writer()
            if (
                now > self._interval_start_monotonic
                and (self._events or self._event_paths)
            ):
                self._queue_interval(
                    self._interval_start_time,
                    wall_time,
                    partial=True,
                )
            self._active = False
            self._jobs.put(None)
            worker = self._worker

        if wait and worker is not None:
            worker.join(timeout=timeout)

    def _ensure_event_writer(self, frame):
        height, width = frame.shape[:2]
        frame_size = (width, height)
        if self._event_writer is not None and self._frame_size != frame_size:
            self._close_event_writer()

        if self._event_writer is None:
            self._event_sequence += 1
            event_directory = self.output_directory / ".event_segments"
            event_directory.mkdir(parents=True, exist_ok=True)
            self._event_path = event_directory / (
                f"event_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_"
                f"{self._event_sequence}.mp4"
            )
            self._event_writer = cv2.VideoWriter(
                str(self._event_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.video_fps,
                frame_size,
            )
            if not self._event_writer.isOpened():
                self._event_writer.release()
                self._event_writer = None
                raise RuntimeError(f"Could not create event video: {self._event_path}")
            self._frame_size = frame_size

    def _close_event_writer(self):
        if self._event_writer is None:
            return
        self._event_writer.release()
        if self._event_path and self._event_path.exists() and self._event_path.stat().st_size:
            self._event_paths.append(self._event_path)
        self._event_writer = None
        self._event_path = None
        self._frame_size = None
        self._last_motion_at = None
        self._event_started_at = None

    def _advance_schedule(self, now):
        while now >= min(self._next_interval_deadline, self._next_day_deadline):
            boundary = min(self._next_interval_deadline, self._next_day_deadline)
            boundary_wall_time = self._interval_start_time + timedelta(
                seconds=boundary - self._interval_start_monotonic
            )
            self._close_event_writer()
            self._queue_interval(
                self._interval_start_time,
                boundary_wall_time,
                partial=boundary < self._next_interval_deadline,
            )

            if boundary >= self._next_day_deadline:
                if self.daily_merge_enabled:
                    self._jobs.put({
                        "type": "daily",
                        "start": self._day_start_time,
                        "end": boundary_wall_time,
                    })
                else:
                    self._jobs.put({"type": "reset_day"})
                self._day_start_time = boundary_wall_time
                self._day_start_monotonic = boundary
                self._next_day_deadline = boundary + 24 * 3600

            self._interval_start_time = boundary_wall_time
            self._interval_start_monotonic = boundary
            self._next_interval_deadline = min(
                boundary + self.interval_seconds,
                self._next_day_deadline,
            )

    def _queue_interval(self, start, end, partial):
        self._jobs.put({
            "type": "interval",
            "start": start,
            "end": end,
            "partial": partial,
            "events": self._events,
            "event_paths": self._event_paths,
        })
        self._events = []
        self._event_paths = []

    def _work(self):
        daily_outputs = []
        merger = VideoMerger()
        while True:
            job = self._jobs.get()
            if job is None:
                self._jobs.task_done()
                return

            try:
                if job["type"] == "interval":
                    output = self._write_interval(job, merger)
                    daily_outputs.append(output)
                    self._notify(output)
                elif job["type"] == "daily":
                    output = self._write_daily(job, daily_outputs, merger)
                    daily_outputs = []
                    self._notify(output)
                else:
                    daily_outputs = []
            except Exception as exc:
                self._notify({
                    "type": "error",
                    "message": f"Summary generation failed: {exc}",
                })
            finally:
                self._jobs.task_done()

    def _write_interval(self, job, merger):
        start = job["start"]
        end = job["end"]
        output_video = None
        if job["event_paths"]:
            output_video = self.output_directory / (
                f"summary_{start.strftime('%Y%m%d_%H%M%S')}.mp4"
            )
            merger.merge_videos(job["event_paths"], output_video)

        report_path = self.output_directory / (
            f"summary_{start.strftime('%Y%m%d_%H%M%S')}.txt"
        )
        report_path.write_text(
            self._format_report(start, end, job["events"], job["partial"], output_video),
            encoding="utf-8",
        )

        for event_path in job["event_paths"]:
            event_path.unlink(missing_ok=True)

        return {
            "type": "interval",
            "report_path": str(report_path),
            "video_path": str(output_video) if output_video else None,
            "partial": job["partial"],
        }

    def _write_daily(self, job, interval_outputs, merger):
        start = job["start"]
        video_paths = [
            output["video_path"]
            for output in interval_outputs
            if output["video_path"]
        ]
        output_video = None
        if video_paths:
            output_video = self.output_directory / (
                f"daily_summary_{start.strftime('%Y%m%d_%H%M%S')}.mp4"
            )
            merger.merge_videos(video_paths, output_video)

        report_path = self.output_directory / (
            f"daily_summary_{start.strftime('%Y%m%d_%H%M%S')}.txt"
        )
        sections = []
        for output in interval_outputs:
            report_file = Path(output["report_path"])
            if report_file.exists():
                sections.append(report_file.read_text(encoding="utf-8"))
        report_path.write_text(
            f"24-hour CCTV summary\nPeriod: {start:%Y-%m-%d %H:%M:%S} - "
            f"{job['end']:%Y-%m-%d %H:%M:%S}\n\n"
            + ("\n".join(sections) if sections else "No interval reports were generated.\n"),
            encoding="utf-8",
        )
        return {
            "type": "daily",
            "report_path": str(report_path),
            "video_path": str(output_video) if output_video else None,
            "interval_count": len(interval_outputs),
        }

    @staticmethod
    def _format_report(start, end, events, partial, video_path):
        title = "Partial CCTV interval summary" if partial else "CCTV interval summary"
        lines = [
            title,
            f"Period: {start:%Y-%m-%d %H:%M:%S} - {end:%Y-%m-%d %H:%M:%S}",
            f"Events recorded: {len(events)}",
        ]
        if video_path:
            lines.append(f"Event video: {video_path}")
        else:
            lines.append("Event video: none (no motion clips in this interval)")

        if events:
            lines.extend(("", "Event timeline:"))
            lines.extend(
                f"- {event['timestamp']}  {event['description']}"
                for event in events
            )
        else:
            lines.extend(("", "No motion or alert events were recorded."))
        return "\n".join(lines) + "\n"

    def _notify(self, result):
        if self.on_result is not None:
            self.on_result(result)
