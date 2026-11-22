"""MP4 writing and reading for recorded camera streams.

Frames are written as they are captured (nothing is buffered in memory) with
whichever encoder is installed: PyAV (H.264), imageio-ffmpeg (H.264) or
OpenCV (MPEG-4 Part 2). All three decode with PyAV, which LeRobot uses.
"""
from pathlib import Path

import numpy as np


class VideoWriter:
    def __init__(self, path, fps, size=None):
        self.path, self.fps = Path(path), float(fps)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frames, self.codec = 0, None
        self._impl = None

    def _open(self, height, width):
        try:
            import av
            container = av.open(str(self.path), "w")
            stream = container.add_stream("libx264", rate=int(round(self.fps)))
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            stream.options = {"crf": "20", "preset": "veryfast"}
            self._impl, self.codec = ("av", container, stream), "h264"
            return
        except Exception:
            pass
        try:
            import imageio.v2 as imageio
            writer = imageio.get_writer(str(self.path), fps=self.fps, codec="libx264", quality=8,
                                        macro_block_size=1, ffmpeg_log_level="error")
            self._impl, self.codec = ("imageio", writer), "h264"
            return
        except Exception:
            pass
        import cv2
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"No video encoder available for {self.path}")
        self._impl, self.codec = ("cv2", writer), "mpeg4"

    def write(self, rgb):
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        if self._impl is None:
            self._open(*rgb.shape[:2])
        kind = self._impl[0]
        if kind == "av":
            import av
            _, container, stream = self._impl
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                container.mux(packet)
        elif kind == "imageio":
            self._impl[1].append_data(rgb)
        else:
            self._impl[1].write(rgb[..., ::-1])
        self.frames += 1

    def close(self):
        if self._impl is None:
            return
        kind = self._impl[0]
        if kind == "av":
            _, container, stream = self._impl
            for packet in stream.encode():
                container.mux(packet)
            container.close()
        elif kind == "imageio":
            self._impl[1].close()
        else:
            self._impl[1].release()
        self._impl = None


def read_frames(path):
    """All frames of a video as [N, H, W, 3] uint8."""
    try:
        import av
        with av.open(str(path)) as container:
            return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])
    except ImportError:
        import cv2
        capture, frames = cv2.VideoCapture(str(path)), []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame[..., ::-1])
        capture.release()
        return np.stack(frames)
