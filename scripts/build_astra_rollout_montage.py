#!/usr/bin/env python3
"""Build the release Astra 4 x 4 montage from the unchanged recorded movies.

CPU only. Requires NumPy, OpenCV, Pillow and an FFmpeg with libx264. Examples::

    python scripts/build_astra_rollout_montage.py --preview-only --output /tmp/preview
    python scripts/build_astra_rollout_montage.py --ffmpeg /path/to/ffmpeg

Each source movie is sampled from its first to its last frame over 36 seconds.
Short movies repeat decoded frames; long movies skip decoded frames. No motion
interpolation, looping, new camera render, simulator or model generation is used.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT, FPS = 3840, 2160, 24
BODY_SECONDS, INTRO_SECONDS, OUTRO_SECONDS = 36, 1.25, 2.5
BODY_FRAMES = round(BODY_SECONDS * FPS)
INTRO_FRAMES = round(INTRO_SECONDS * FPS)
OUTRO_FRAMES = round(OUTRO_SECONDS * FPS)
TOTAL_FRAMES = INTRO_FRAMES + BODY_FRAMES + OUTRO_FRAMES
DEFAULT_CROP = (73, 118, 1287, 724)
EXPECTED = (
    (18, "A"), (18, "B"), (32, "A"), (42, "A"),
    (49, "A"), (51, "A"), (51, "B"), (53, "B"),
    (66, "B"), (67, "A"), (68, "A"), (68, "B"),
    (69, "A"), (95, "A"), (96, "C"), (100, "A"),
)
SHORT_LABELS = {
    (18, "A"): ("Bottle delivery", "Sparkling water"),
    (18, "B"): ("Bottle delivery", "Orange juice"),
    (32, "A"): ("Wave greeting", "Wave"),
    (42, "A"): ("Keys to center", "Table center"),
    (49, "A"): ("Phone to charger", "Screen-up charging"),
    (51, "A"): ("Stamp press", "Light + brief"),
    (51, "B"): ("Stamp press", "Deep + long"),
    (53, "B"): ("Tablet to center", "Flat + screen-up"),
    (66, "B"): ("Right-side transfer", "Around the right"),
    (67, "A"): ("Label toward user", "Label faces user"),
    (68, "A"): ("Lifted transfer", "Lift + carry"),
    (68, "B"): ("Lifted transfer", "Slide on table"),
    (69, "A"): ("Handle grasp", "By the handle"),
    (95, "A"): ("Seated mirror", "Lower + tilt up"),
    (96, "C"): ("Close curtains", "Both panels closed"),
    (100, "A"): ("Monitor tilt", "Forward + tilt up"),
}
COLLECTIONS = ("astra_task_demos", "astra_batch2_demos", "astra_batch3_demos")
NAVY, CARD, EDGE = (7, 16, 29), (11, 25, 40), (38, 66, 82)
WHITE, MUTED, MINT = (240, 248, 251), (155, 184, 198), (111, 243, 206)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def repository_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or non-repository source file: {value}")
    return path


def link(path: str) -> str:
    return "https://github.com/HHD000EXE/PersonaRobotBench/blob/main/" + path


def select_sources(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Select by the current public package registry, not historical task IDs."""
    spec = importlib.util.spec_from_file_location("montage_public_registry", root / "scripts/task_registry.py")
    assert spec and spec.loader
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    packages = {folder: number for number, _alias, folder in registry.ALL_TASKS if 1 <= number <= 100}
    if len(packages) != 100:
        raise ValueError("Expected exactly 100 distinct current release task packages")
    selected, manifests = [], []
    for collection in COLLECTIONS:
        manifest_path = root / "docs/assets" / collection / "manifest.json"
        source = json.loads(manifest_path.read_text())
        manifests.append({"path": relative(manifest_path, root), "sha256": sha256(manifest_path)})
        if "tasks" in source:
            rows = [(task, episode) for task in source["tasks"] for episode in task["episodes"]]
        else:
            rows = [(episode, episode) for episode in source["episodes"]]
        for task, episode in rows:
            package = task["package"]
            if package not in packages:
                continue
            current_id, persona = packages[package], episode["persona"]
            if "tasks" in source:
                base = manifest_path.parent
                video = base / episode["video"]
                digest = episode["video_sha256"]
                refs = {key: {"path": relative(base / episode[key], root)}
                        for key in ("evidence", "report", "verification", "member_manifest") if key in episode}
                if "evidence" in refs:
                    refs["evidence"]["sha256"] = episode.get("evidence_sha256")
                recorded_id = task["recorded_task_id"]
            else:
                video = root / episode["video"]["path"]
                digest = episode["video"]["sha256"]
                refs = {key: dict(episode[key]) for key in
                        ("evidence", "report", "verification", "evidence_members", "sources") if key in episode}
                recorded_id = episode["task"]
            for ref in refs.values():
                repository_path(root, ref["path"])
                ref["url"] = link(ref["path"])
            video = repository_path(root, relative(video, root))
            actual_sha = sha256(video)
            if actual_sha != digest:
                raise ValueError(f"Source movie SHA-256 mismatch: {video}")
            selected.append({
                "current_task_id": current_id, "recorded_task_id": recorded_id,
                "persona": persona, "package": package, "title": task["title"],
                "preference": episode["preference"], "run": episode.get("run"),
                "source_manifest": relative(manifest_path, root),
                "source_video": {"path": relative(video, root), "sha256": actual_sha,
                                 "bytes": video.stat().st_size, "url": link(relative(video, root))},
                "source_manifest_metadata": {key: episode[key] for key in ("frames", "fps", "duration_s") if key in episode},
                "evidence": refs,
            })
    selected.sort(key=lambda row: (row["current_task_id"], row["persona"]))
    identities = tuple((row["current_task_id"], row["persona"]) for row in selected)
    if identities != EXPECTED:
        raise ValueError(f"Release recordings changed; review the selection before rebuilding: {identities}")
    return selected, manifests


def open_capture(path: Path) -> cv2.VideoCapture:
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    else:
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise ValueError(f"Could not decode source movie: {path}")
    return capture


class SourceReader:
    """Keep one decoded frame per source and advance only forwards for encoding."""

    def __init__(self, root: Path, row: dict[str, Any], crop: tuple[int, int, int, int]):
        self.path = root / row["source_video"]["path"]
        self.capture = open_capture(self.path)
        self.index, self.frame = -1, None
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        width, height = (int(self.capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if self.count < 2 or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"Invalid movie timing: {self.path}")
        x, y, w, h = crop
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            raise ValueError(f"Invalid crop {crop} for {width} x {height}: {self.path}")
        self.crop = crop
        expected = row["source_manifest_metadata"]
        if "frames" in expected and self.count != expected["frames"]:
            raise ValueError(f"Frame count disagrees with source manifest: {self.path}")
        if abs(self.fps - float(expected["fps"])) > 1e-4:
            raise ValueError(f"Frame rate disagrees with source manifest: {self.path}")
        if abs(self.count / self.fps - float(expected["duration_s"])) > 1 / self.fps + 1e-6:
            raise ValueError(f"Duration disagrees with source manifest: {self.path}")
        row["source_video"].update({"width": width, "height": height, "fps": self.fps,
                                     "frames": self.count, "duration_s": self.count / self.fps})

    def at(self, target: int) -> np.ndarray:
        if target < self.index:
            raise ValueError("Encoding decoder must advance monotonically")
        if target >= self.count:
            raise ValueError(f"Requested non-existent source frame {target}: {self.path}")
        if target != self.index:
            while self.index < target:
                if not self.capture.grab():
                    raise ValueError(f"Decode stopped before source frame {target}: {self.path}")
                self.index += 1
            ok, self.frame = self.capture.retrieve()
            if not ok or self.frame is None:
                raise ValueError(f"Cannot retrieve source frame {target}: {self.path}")
        x, y, w, h = self.crop
        return self.frame[y:y + h, x:x + w]

    def preview(self, target: int) -> np.ndarray:
        # Preview seeking never participates in the sequential production encoder.
        if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, target):
            raise ValueError(f"Cannot seek preview frame: {self.path}")
        self.index = target - 1
        return self.at(target)

    def verify_eof(self) -> None:
        if self.index != self.count - 1 or self.capture.grab():
            raise ValueError(f"Source frame count did not match the decoded full interval: {self.path}")

    def close(self) -> None:
        self.capture.release()


def source_index(body_frame: int, source_frames: int) -> int:
    # Integer nearest-neighbour sampling; ties round upwards, endpoints are exact.
    denominator = BODY_FRAMES - 1
    return (2 * body_frame * (source_frames - 1) + denominator) // (2 * denominator)


def find_font(requested: str | None, bold: bool) -> Path:
    candidates = [requested] if requested else []
    candidates += (["/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
                    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
                   ["/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
                    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for path in candidates:
        if path and Path(path).is_file():
            return Path(path)
    raise FileNotFoundError("Pass a TrueType font with --font or --font-bold")


class Layout:
    def __init__(self, rows: list[dict[str, Any]], readers: list[SourceReader], normal_font: Path, bold_font: Path):
        self.rows, self.readers = rows, readers
        self.fonts = {name: ImageFont.truetype(str(bold_font if bold else normal_font), size)
                      for name, size, bold in (("brand", 40, True), ("headline", 66, True),
                                               ("sub", 25, False), ("title", 31, True),
                                               ("tag", 24, True), ("small", 22, False),
                                               ("number", 29, True))}
        # A slightly lighter top gradient keeps the artwork restrained, not flat.
        yy = np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None, None]
        top, bottom = np.array((13, 29, 45)), np.array(NAVY)
        background = np.broadcast_to((top * (1 - yy) + bottom * yy).astype(np.uint8), (HEIGHT, WIDTH, 3)).copy()
        self.base = Image.fromarray(background)
        draw = ImageDraw.Draw(self.base)
        draw.rounded_rectangle((56, 38, 65, 124), radius=4, fill=MINT)
        draw.text((87, 34), "PersonaRobotBench", font=self.fonts["brand"], fill=WHITE)
        draw.text((88, 84), "13 TASKS / 16 PERSONA EPISODES  ·  GPT-6 ASTRA + G1", font=self.fonts["sub"], fill=MUTED)
        headline = "16 ROLLOUTS. ONE VIEW."
        draw.text((WIDTH - 77 - draw.textlength(headline, font=self.fonts["headline"]), 42),
                  headline, font=self.fonts["headline"], fill=WHITE)
        self.slots = []
        margin, gap, grid_y, card_w, card_h = 56, 18, 154, 918, 460
        # The final right margin is the same as the left: 4*918+3*18+2*56 = 3838.
        for i, (row, reader) in enumerate(zip(rows, readers)):
            col, r = i % 4, i // 4
            x, y = margin + col * (card_w + gap), grid_y + r * (card_h + gap)
            draw.rounded_rectangle((x, y, x + card_w, y + card_h), radius=13, fill=CARD, outline=EDGE, width=2)
            draw.line((x + 16, y + 1, x + 91, y + 1), fill=MINT, width=3)
            title, preference = SHORT_LABELS[(row["current_task_id"], row["persona"])]
            number = f"{row['current_task_id']:03d}"
            draw.text((x + 18, y + 11), number, font=self.fonts["number"], fill=MINT)
            draw.text((x + 91, y + 9), title, font=self.fonts["title"], fill=WHITE)
            pill = (x + card_w - 158, y + 9, x + card_w - 17, y + 44)
            draw.rounded_rectangle(pill, radius=16, fill=(24, 64, 67))
            persona_text = f"PERSONA {row['persona']}"
            draw.text((pill[0] + (pill[2] - pill[0] - draw.textlength(persona_text, font=self.fonts["tag"])) / 2,
                       y + 13), persona_text, font=self.fonts["tag"], fill=MINT)
            viewport = (x + 10, y + 54, card_w - 20, card_h - 95)
            vx, vy, vw, vh = viewport
            _cx, _cy, cw, ch = reader.crop
            scale = min(vw / cw, vh / ch)
            iw, ih = round(cw * scale), round(ch * scale)
            image_rect = (vx + (vw - iw) // 2, vy + (vh - ih) // 2, iw, ih)
            draw.text((x + 20, y + card_h - 34), preference, font=self.fonts["small"], fill=MUTED)
            speed = reader.count / reader.fps / BODY_SECONDS
            speed_text = f"{speed:.2f}×"
            draw.text((x + card_w - 21 - draw.textlength(speed_text, font=self.fonts["tag"]), y + card_h - 35),
                      speed_text, font=self.fonts["tag"], fill=MINT)
            slot = {"slot": i + 1, "row": r + 1, "column": col + 1,
                    "card_xywh": [x, y, card_w, card_h], "image_xywh": list(image_rect),
                    "source_crop_xywh": list(reader.crop), "short_title": title,
                    "short_preference": preference, "display_speed_multiplier": speed,
                    "display_speed_label": speed_text}
            self.slots.append(slot)
            row["presentation"] = slot
        draw.text((58, 2130), "SELECTED DEVELOPMENT EPISODES  /  CROPPED OVERVIEW CAMERA  /  ORIGINAL FULL VIDEOS LINKED IN README",
                  font=self.fonts["small"], fill=MUTED)
        self.base_array = np.array(self.base)

    def compose(self, images: list[np.ndarray], progress: float, phase: str, poster: bool = False) -> np.ndarray:
        frame = self.base_array.copy()
        for image, slot in zip(images, self.slots):
            x, y, w, h = slot["image_xywh"]
            resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            frame[y:y + h, x:x + w] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        canvas = Image.fromarray(frame)
        draw = ImageDraw.Draw(canvas)
        # All tiles remain visible during the introductory and final holds.
        text = "FIRST FRAME  ·  ALL 16 EPISODES" if phase == "intro" else (
            "FINAL FRAME  ·  COMPLETE SOURCE INTERVALS" if phase == "outro" else
            "TIME-NORMALIZED  ·  EACH EPISODE RUNS START TO FINISH IN 36 s")
        draw.text((58, 2092), text, font=self.fonts["small"], fill=MINT)
        bar_left, bar_right, bar_y = 2200, 3784, 2106
        draw.rounded_rectangle((bar_left, bar_y, bar_right, bar_y + 7), radius=3, fill=EDGE)
        if progress > 0:
            draw.rounded_rectangle((bar_left, bar_y, bar_left + max(7, round((bar_right - bar_left) * progress)), bar_y + 7),
                                   radius=3, fill=MINT)
        if poster:
            # Put the play affordance in the global header, never over a scene.
            x, y = 2137, 48
            draw.rounded_rectangle((x, y, x + 260, y + 62), radius=30, fill=MINT)
            draw.polygon(((x + 27, y + 16), (x + 27, y + 46), (x + 51, y + 31)), fill=NAVY)
            draw.text((x + 67, y + 15), f"PLAY {TOTAL_FRAMES / FPS:.0f} s", font=self.fonts["title"], fill=NAVY)
        return np.asarray(canvas)


def find_ffmpeg(requested: str | None, root: Path) -> str:
    if requested:
        path = Path(requested).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"FFmpeg not found: {path}")
        return str(path)
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    candidates = sorted((root / ".runtime/video-tools/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-*"))
    if candidates:
        return str(candidates[0])
    raise FileNotFoundError("Install FFmpeg with libx264 or pass --ffmpeg; no dependencies are downloaded")


def parse_crop(value: str) -> tuple[int, int, int, int]:
    try:
        crop = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Crop must be x,y,width,height") from exc
    if len(crop) != 4:
        raise argparse.ArgumentTypeError("Crop must be x,y,width,height")
    return crop


def build(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "docs/assets/astra_rollout_montage"
    output.mkdir(parents=True, exist_ok=True)
    for existing in ("manifest.json", "poster.jpg", "astra_rollouts_16.mp4"):
        if (output / existing).exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {output / existing}; use --overwrite or a fresh output directory")
    cv2.setNumThreads(1)
    rows, sources = select_sources(root)
    overrides = json.loads(args.crop_overrides.read_text()) if args.crop_overrides else {}
    unknown_overrides = set(overrides) - {f"{number}{persona}" for number, persona in EXPECTED}
    if unknown_overrides:
        raise ValueError(f"Unknown crop override identities: {sorted(unknown_overrides)}")
    readers = []
    try:
        for row in rows:
            identity = f"{row['current_task_id']}{row['persona']}"
            crop = tuple(overrides.get(identity, args.crop))
            readers.append(SourceReader(root, row, crop))
        normal, bold = find_font(args.font, False), find_font(args.font_bold, True)
        layout = Layout(rows, readers, normal, bold)
        for row, reader in zip(rows, readers):
            row["resampling"] = {
                "method": "nearest source frame; ties upwards; monotonic full-interval mapping",
                "formula": "floor((2*k*(source_frames-1)+(body_frames-1))/(2*(body_frames-1)))",
                "body_frames": BODY_FRAMES, "source_first_frame": 0, "source_last_frame": reader.count - 1,
                "approximate_speed_multiplier": reader.count / reader.fps / BODY_SECONDS,
                "endpoint_interval_speed_multiplier": ((reader.count - 1) / reader.fps) / ((BODY_FRAMES - 1) / FPS),
                "sample_mapping": [{"body_frame": k, "output_frame": INTRO_FRAMES + k,
                                    "source_frame": source_index(k, reader.count),
                                    "source_time_s": source_index(k, reader.count) / reader.fps}
                                   for k in (0, (BODY_FRAMES - 1) // 2, BODY_FRAMES - 1)],
            }
        manifest = {
            "schema": "persona_robot_bench.astra-montage/1",
            "status": "preview_only" if args.preview_only else "encoding",
            "scope": "16 selected historical development episodes for 13 current release tasks; not 100-task coverage, a success-rate estimate, or fresh validation of current main scenes.",
            "model": "gpt-6-astra", "robot": "Unitree G1",
            "source_manifests": sources,
            "public_registry": {"path": "scripts/task_registry.py", "sha256": sha256(root / "scripts/task_registry.py")},
            "output": {"width": WIDTH, "height": HEIGHT, "fps": FPS,
                       "frames": TOTAL_FRAMES, "duration_s": TOTAL_FRAMES / FPS,
                       "intro_hold_frames": INTRO_FRAMES, "body_frames": BODY_FRAMES,
                       "final_hold_frames": OUTRO_FRAMES, "audio": False},
            "edits": {"grid": [4, 4], "all_tiles_always_visible": True,
                      "source_camera": "existing third-person Overview viewport",
                      "cropping": "Burned-in dashboards, top/bottom text and both right-side robot-camera panels are omitted; the retained overview viewport is aspect-fit without additional scene cropping.",
                      "retiming": "Each complete original movie interval is independently mapped to the same 36 s body; first and last frames are held for 1.25 s and 2.5 s. Displayed speed is original movie duration / 36 s, rounded to two decimals.",
                      "no_looping": True, "no_motion_interpolation": True,
                      "no_generated_scene_frames": True, "original_source_files_modified": False,
                      "lossy_recompression": "H.264 libx264 yuv420p"},
            "reproducer": {"path": relative(Path(__file__), root), "sha256": sha256(Path(__file__)),
                           "python_version": sys.version.split()[0], "opencv_version": cv2.__version__,
                           "numpy_version": np.__version__, "pillow_version": Image.__version__,
                           "fonts": [{"path": str(font), "sha256": sha256(font)} for font in (normal, bold)]},
            "episodes": rows,
        }
        poster_index = round((BODY_FRAMES - 1) * args.poster_progress)
        manifest["poster"] = {"path": "poster.jpg", "body_frame": poster_index,
                              "normalized_progress": poster_index / (BODY_FRAMES - 1),
                              "play_affordance": "header only; poster only"}
        if args.preview_only:
            images = [reader.preview(source_index(poster_index, reader.count)) for reader in readers]
            frame = layout.compose(images, poster_index / (BODY_FRAMES - 1), "body", poster=True)
            Image.fromarray(frame).save(output / "poster.jpg", quality=94, subsampling=0)
            manifest["poster"]["sha256"] = sha256(output / "poster.jpg")
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(f"Preview only: {output / 'poster.jpg'}", flush=True)
            return
        ffmpeg = find_ffmpeg(args.ffmpeg, root)
        ffmpeg_version = subprocess.run([ffmpeg, "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
        video = output / "astra_rollouts_16.mp4"
        temporary_video = output / ".astra_rollouts_16.encoding.mp4"
        command = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", "-f", "rawvideo",
                   "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
                   "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", args.preset,
                   "-crf", str(args.crf), "-threads", "2", "-maxrate", "12M", "-bufsize", "24M",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary_video)]
        manifest["reproducer"].update({"ffmpeg_version": ffmpeg_version, "ffmpeg_command": command})
        # A failed encode never writes a complete manifest or replaces the final video.
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        assert process.stdin
        written = 0
        try:
            first = [reader.at(0) for reader in readers]
            intro = layout.compose(first, 0, "intro")
            for _ in range(INTRO_FRAMES):
                process.stdin.write(intro.tobytes())
                written += 1
            last = None
            for k in range(BODY_FRAMES):
                images = [reader.at(source_index(k, reader.count)) for reader in readers]
                progress = k / (BODY_FRAMES - 1)
                frame = layout.compose(images, progress, "body")
                process.stdin.write(frame.tobytes())
                written += 1
                if k == poster_index:
                    poster = layout.compose(images, progress, "body", poster=True)
                    Image.fromarray(poster).save(output / "poster.jpg", quality=94, subsampling=0)
                if k == BODY_FRAMES - 1:
                    last = layout.compose(images, 1, "outro")
                if k % (FPS * 3) == 0:
                    print(f"Composed {written}/{TOTAL_FRAMES} frames ({progress:.0%} of source intervals)", flush=True)
            assert last is not None
            for _ in range(OUTRO_FRAMES):
                process.stdin.write(last.tobytes())
                written += 1
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("FFmpeg failed; output is incomplete")
            for reader in readers:
                reader.verify_eof()
            if written != TOTAL_FRAMES:
                raise RuntimeError(f"Incorrect output frame count: {written}")
        except BaseException:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                process.terminate()
            process.wait()
            raise
        temporary_video.replace(video)
        # Bind the unchanged complete source movies again after decoding.
        for row in rows:
            if sha256(root / row["source_video"]["path"]) != row["source_video"]["sha256"]:
                raise RuntimeError("A source movie changed during the build")
        manifest["status"] = "complete"
        manifest["output"].update({"path": video.name, "sha256": sha256(video), "bytes": video.stat().st_size,
                                   "frames_written": written, "all_source_intervals_decoded_to_eof": True})
        manifest["poster"]["sha256"] = sha256(output / "poster.jpg")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Complete: {video} ({video.stat().st_size / 1024**2:.1f} MiB)", flush=True)
    finally:
        for reader in readers:
            reader.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="Default: docs/assets/astra_rollout_montage")
    parser.add_argument("--preview-only", action="store_true", help="Write a poster and preview manifest, without encoding a movie")
    parser.add_argument("--crop", type=parse_crop, default=DEFAULT_CROP, help="Source Overview crop x,y,width,height")
    parser.add_argument("--crop-overrides", type=Path, help='Optional JSON mapping identity (e.g. "18A") to [x,y,w,h]')
    parser.add_argument("--poster-progress", type=float, default=0.35)
    parser.add_argument("--font", help="Regular TrueType font")
    parser.add_argument("--font-bold", help="Bold TrueType font")
    parser.add_argument("--ffmpeg", help="Path to FFmpeg with libx264")
    parser.add_argument("--preset", choices=("fast", "medium"), default="fast")
    parser.add_argument("--crf", type=int, default=22)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.poster_progress <= 1:
        parser.error("--poster-progress must be between 0 and 1")
    if not 0 <= args.crf <= 51:
        parser.error("--crf must be between 0 and 51")
    build(args)


if __name__ == "__main__":
    main()
