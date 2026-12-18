import shutil
from pathlib import Path

import cv2


class VideoMerger:
    def merge_videos(self, input_paths, output_path):
        inputs = [Path(path) for path in input_paths]
        if not inputs:
            raise ValueError("at least one video is required")
        for path in inputs:
            if not path.is_file():
                raise FileNotFoundError(f"Video not found: {path}")

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if len(inputs) == 1:
            shutil.copyfile(inputs[0], output)
            return output

        writer = None
        output_size = None
        output_fps = 10.0
        frames_written = 0
        try:
            for input_path in inputs:
                capture = cv2.VideoCapture(str(input_path))
                if not capture.isOpened():
                    capture.release()
                    raise OSError(f"Could not open video: {input_path}")

                source_fps = capture.get(cv2.CAP_PROP_FPS)
                if writer is None and source_fps > 0:
                    output_fps = source_fps

                try:
                    while True:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        if writer is None:
                            output_size = (frame.shape[1], frame.shape[0])
                            writer = cv2.VideoWriter(
                                str(output),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                output_fps,
                                output_size,
                            )
                            if not writer.isOpened():
                                raise OSError(f"Could not create merged video: {output}")

                        if (frame.shape[1], frame.shape[0]) != output_size:
                            frame = cv2.resize(frame, output_size)
                        writer.write(frame)
                        frames_written += 1
                finally:
                    capture.release()
        finally:
            if writer is not None:
                writer.release()

        if frames_written == 0:
            raise ValueError("input videos contained no readable frames")
        return output
