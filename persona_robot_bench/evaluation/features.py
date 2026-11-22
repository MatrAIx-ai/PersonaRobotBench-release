"""Measurable frame-difference descriptors, not inferred persona attributes."""
import hashlib
import math
from pathlib import Path
import statistics
import subprocess

FEATURE_NAMES = ["motion_mean", "motion_std", "motion_acceleration", "motion_peak",
                 "motion_centroid_x", "motion_centroid_y", "motion_left_fraction", "motion_top_fraction"]


def video_features(path, *, fps=8, size=32, max_seconds=120):
    """Decode a bounded already-trimmed clip without extracting image files.

    Frame difference statistics include source/camera confounds. They are a pipeline
    baseline, not a body/hand tracker or evidence of stable human style.
    """
    path = Path(path)
    command = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-t", str(max_seconds),
               "-vf", f"fps={fps},scale={size}:{size}", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
    raw = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180).stdout
    pixels = size * size
    count = len(raw) // pixels
    if count < 3 or len(raw) % pixels:
        raise ValueError(f"Too few decoded frames in {path}")
    motion, xs, ys, lefts, tops = [], [], [], [], []
    prior = raw[:pixels]
    for i in range(1, count):
        frame = raw[i * pixels:(i + 1) * pixels]
        diff = [abs(a - b) for a, b in zip(frame, prior)]
        total = sum(diff)
        motion.append(total / (pixels * 255))
        if total:
            xs.append(sum(d * (j % size) / (size - 1) for j, d in enumerate(diff)) / total)
            ys.append(sum(d * (j // size) / (size - 1) for j, d in enumerate(diff)) / total)
            lefts.append(sum(d for j, d in enumerate(diff) if j % size < size / 2) / total)
            tops.append(sum(d for j, d in enumerate(diff) if j // size < size / 2) / total)
        prior = frame
    average = lambda values: statistics.fmean(values) if values else 0.0
    vector = [average(motion), statistics.pstdev(motion), average([abs(b-a) for a,b in zip(motion,motion[1:])]),
              max(motion), average(xs), average(ys), average(lefts), average(tops)]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"vector": vector, "names": FEATURE_NAMES, "source_sha256": digest.hexdigest(),
            "decoded_frames": count, "fps": fps, "size": size, "max_seconds": max_seconds,
            "method": "grayscale_frame_difference_v1", "contains_identity_label": False}
