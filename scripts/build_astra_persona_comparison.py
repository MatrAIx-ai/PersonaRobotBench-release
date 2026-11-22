#!/usr/bin/env python3
"""Build a three-task, complete-persona comparison from existing Astra movies.

CPU only; no source movie, simulator, or original montage builder is changed.
Each column shares one task instruction; Persona A is above Persona B. Examples::

    python scripts/build_astra_persona_comparison.py --preview-only \
        --output outputs/astra_persona_comparison/layout_preview
    python scripts/build_astra_persona_comparison.py

The complete original intervals are independently retimed to the same 36-second
body, with the exact first/last source frames held for 1.25/2.5 seconds. Source
frames are sampled without motion interpolation, looping, or generated imagery.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

# Loading this script by file path remains supported outside the repository cwd.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))
os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Reuse the immutable original selector, decoder, and endpoint-exact sampler.
import build_astra_rollout_montage as original
from build_astra_rollout_montage import (
    BODY_FRAMES, BODY_SECONDS, DEFAULT_CROP, FPS, HEIGHT, INTRO_FRAMES,
    OUTRO_FRAMES, TOTAL_FRAMES, WIDTH, SourceReader, find_ffmpeg, find_font,
    relative, repository_path, select_sources, sha256, source_index,
)

TASK_IDS = (18, 51, 68)
EXPECTED = tuple((task, persona) for task in TASK_IDS for persona in ("A", "B"))
INSTRUCTIONS = {
    18: "Get me a bottle of something to drink from the fridge.",
    51: "Use the stamp press for me.",
    68: "Move this container to the target area.",
}
TITLES = {18: "Bottle delivery", 51: "Stamp press", 68: "Container transfer"}
TARGETS = {
    (18, "A"): ("Sugar-free sparkling water", ""),
    (18, "B"): ("Orange juice", ""),
    (51, "A"): ("Light press · 20–35 mm · 0.25–0.65 s", ""),
    (51, "B"): ("Firm press · 45–65 mm · 1.0–1.8 s", ""),
    (68, "A"): ("Lift clear of table & carry", ""),
    (68, "B"): ("Slide on table · keep supported", ""),
}
NAVY, CARD, EDGE = (7, 16, 29), (11, 25, 40), (38, 66, 82)
WHITE, MUTED = (240, 248, 251), (155, 184, 198)
CYAN, AMBER = (108, 224, 244), (255, 198, 110)
ACCENTS = {"A": CYAN, "B": AMBER}


def paired_sources(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]]]:
    """Take only full persona sets from the previous 16-episode release pool."""
    pool, manifests = select_sources(root)
    rows = [row for row in pool if row["current_task_id"] in TASK_IDS]
    identities = tuple((row["current_task_id"], row["persona"]) for row in rows)
    if identities != EXPECTED:
        raise ValueError(f"Expected the six reviewed persona recordings, found {identities}")
    configurations = []
    for task in TASK_IDS:
        selected = [row for row in rows if row["current_task_id"] == task]
        packages = {row["package"] for row in selected}
        if len(packages) != 1:
            raise ValueError(f"Task {task} has ambiguous recorded package identities")
        package = selected[0]["package"]
        persona_path = repository_path(root, f"tasks/{package}/config/personas.json")
        task_path = repository_path(root, f"tasks/{package}/config/task.json")
        personas = json.loads(persona_path.read_text())
        config = json.loads(task_path.read_text())
        configured_personas = set(personas)
        recorded_personas = {row["persona"] for row in selected}
        if configured_personas != recorded_personas or configured_personas != {"A", "B"}:
            raise ValueError(f"Task {task}: incomplete persona coverage {recorded_personas} vs {configured_personas}")
        if config["instruction"] != INSTRUCTIONS[task]:
            raise ValueError(f"Task {task}: review the changed task instruction")
        # These semantic checks bind the concise on-screen targets to the config.
        preferences = {p: personas[p]["preferences"] for p in ("A", "B")}
        if task == 18:
            correct_targets = (preferences["A"]["beverage"] == "sparkling_water"
                               and preferences["B"]["beverage"] == "orange_juice"
                               and "sugar-free" in personas["A"]["preference_text"].lower())
        elif task == 51:
            correct_targets = (preferences["A"]["compression_range_m"] == [0.02, 0.035]
                               and preferences["B"]["compression_range_m"] == [0.045, 0.065]
                               and preferences["A"]["continuous_dwell_range_s"] == [0.25, 0.65]
                               and preferences["B"]["continuous_dwell_range_s"] == [1.0, 1.8])
        elif task == 68:
            correct_targets = (preferences["A"]["strategy"] == "carry"
                               and preferences["B"]["strategy"] == "slide")
        if not correct_targets:
            raise ValueError(f"Task {task}: review the changed persona targets")
        configurations.append({
            "current_task_id": task, "package": package,
            "configured_personas": sorted(configured_personas),
            "included_personas": sorted(recorded_personas), "complete_persona_set": True,
            "instruction": config["instruction"],
            "task_config": {"path": relative(task_path, root), "sha256": sha256(task_path)},
            "persona_config": {"path": relative(persona_path, root), "sha256": sha256(persona_path)},
            "personas": personas,
        })
    return rows, manifests, configurations


def fit_font(draw: ImageDraw.ImageDraw, text: str, path: Path, size: int, width: int, minimum: int) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(path), size)
    while draw.textlength(text, font=font) > width and size > minimum:
        size -= 1
        font = ImageFont.truetype(str(path), size)
    if draw.textlength(text, font=font) > width:
        raise ValueError(f"Text does not fit its layout region: {text}")
    return font


def wrapped_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = (line + " " + word).strip()
        if draw.textlength(candidate, font=font) > width and line:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


class Layout:
    def __init__(self, rows: list[dict[str, Any]], readers: list[SourceReader], normal: Path, bold: Path):
        self.rows, self.readers = rows, readers
        self.fonts = {name: ImageFont.truetype(str(bold if is_bold else normal), size)
                      for name, size, is_bold in (
                          ("brand", 41, True), ("headline", 61, True), ("sub", 25, False),
                          ("task", 41, True), ("title", 40, True), ("instruction", 32, False),
                          ("persona", 33, True), ("target", 29, True), ("detail", 27, False),
                          ("speed", 27, True), ("small", 25, False), ("play", 30, True))}
        yy = np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None, None]
        background = np.broadcast_to((np.array((13, 29, 45)) * (1 - yy) + np.array(NAVY) * yy).astype(np.uint8),
                                     (HEIGHT, WIDTH, 3)).copy()
        self.base = Image.fromarray(background)
        draw = ImageDraw.Draw(self.base)
        draw.rounded_rectangle((56, 38, 65, 124), radius=4, fill=CYAN)
        draw.text((87, 34), "PersonaRobotBench", font=self.fonts["brand"], fill=WHITE)
        draw.text((88, 88), "3 TASKS / ALL A + B PERSONAS  ·  GPT-6 ASTRA + G1", font=self.fonts["sub"], fill=MUTED)
        # The center of the header is reserved for the poster's play affordance.
        headline = "SAME TASK. DIFFERENT PERSONAS."
        draw.text((WIDTH - 56 - draw.textlength(headline, font=self.fonts["headline"]), 43),
                  headline, font=self.fonts["headline"], fill=WHITE)
        margin, gap, card_w, card_h = 56, 28, 1224, 800
        assert margin * 2 + card_w * 3 + gap * 2 == WIDTH
        for column, task in enumerate(TASK_IDS):
            x = margin + column * (card_w + gap)
            draw.text((x + 4, 164), f"TASK {task:02d}", font=self.fonts["task"], fill=CYAN)
            draw.text((x + 211, 164), TITLES[task], font=self.fonts["title"], fill=WHITE)
            instruction = wrapped_lines(draw, INSTRUCTIONS[task], self.fonts["instruction"], card_w - 12)
            if len(instruction) > 2:
                raise ValueError(f"Instruction exceeds the two-line heading for task {task}")
            for n, line in enumerate(instruction):
                draw.text((x + 4, 223 + 37 * n), line, font=self.fonts["instruction"], fill=MUTED)
            draw.line((x + 4, 291, x + card_w - 4, 291), fill=EDGE, width=2)
        self.slots = []
        for i, (row, reader) in enumerate(zip(rows, readers)):
            task, persona = row["current_task_id"], row["persona"]
            column, grid_row = TASK_IDS.index(task), (0 if persona == "A" else 1)
            x, y = margin + column * (card_w + gap), (316 if grid_row == 0 else 1140)
            accent = ACCENTS[persona]
            draw.rounded_rectangle((x, y, x + card_w, y + card_h), radius=15, fill=CARD, outline=EDGE, width=2)
            draw.line((x + 17, y + 1, x + 180, y + 1), fill=accent, width=4)
            draw.text((x + 22, y + 11), f"PERSONA {persona}", font=self.fonts["persona"], fill=accent)
            speed = reader.count / reader.fps / BODY_SECONDS
            speed_text = f"{speed:.2f}× playback"
            draw.text((x + card_w - 22 - draw.textlength(speed_text, font=self.fonts["speed"]), y + 16),
                      speed_text, font=self.fonts["speed"], fill=accent)
            vx, vy, vw, vh = x + 16, y + 60, card_w - 32, 671
            _cx, _cy, cw, ch = reader.crop
            scale = min(vw / cw, vh / ch)
            iw, ih = round(cw * scale), round(ch * scale)
            image_rect = (vx + (vw - iw) // 2, vy + (vh - ih) // 2, iw, ih)
            target, detail = TARGETS[(task, persona)]
            target_text = "TARGET  ·  " + target
            target_font = fit_font(draw, target_text, bold, 29, card_w - 44, 25)
            target_y = y + 741 if detail else y + 750
            draw.text((x + 22, target_y), target_text, font=target_font, fill=accent)
            if detail:
                draw.text((x + 22, y + 773), detail, font=self.fonts["detail"], fill=MUTED)
            slot = {
                "slot": i + 1, "row": grid_row + 1, "column": column + 1,
                "card_xywh": [x, y, card_w, card_h], "image_xywh": list(image_rect),
                "source_crop_xywh": list(reader.crop), "shared_title": TITLES[task],
                "shared_instruction": INSTRUCTIONS[task], "persona_label": f"PERSONA {persona}",
                "target_text": target, "target_detail": detail,
                "target_scope": "Configured persona target, not a measured rollout statistic",
                "accent_rgb": list(accent), "display_speed_multiplier": speed,
                "display_speed_label": speed_text,
            }
            row["presentation"] = slot
            self.slots.append(slot)
        draw.text((58, 1976), "A / B SHARE THE SAME INSTRUCTION IN EACH COLUMN. TARGETS COME FROM THE TASK PERSONA CONFIGURATIONS.",
                  font=self.fonts["small"], fill=MUTED)
        draw.text((58, 2094), "SELECTED DEVELOPMENT EPISODES  /  ORIGINAL OVERVIEW CAMERA  /  FULL VIDEOS + EVIDENCE LINKED IN README",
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
        text = ("FIRST FRAME  ·  ALL 6 PERSONA EPISODES" if phase == "intro" else
                "FINAL FRAME  ·  COMPLETE SOURCE INTERVALS" if phase == "outro" else
                "TIME-NORMALIZED  ·  EVERY EPISODE RUNS START TO FINISH IN 36 s")
        draw.text((58, 2032), text, font=self.fonts["small"], fill=CYAN)
        bar_left, bar_right, bar_y = 2410, 3784, 2050
        draw.rounded_rectangle((bar_left, bar_y, bar_right, bar_y + 7), radius=3, fill=EDGE)
        if progress > 0:
            draw.rounded_rectangle((bar_left, bar_y, bar_left + max(7, round((bar_right - bar_left) * progress)), bar_y + 7),
                                   radius=3, fill=CYAN)
        if poster:
            # Header only: it never covers any of the six overview viewports.
            x, y = 1076, 49
            draw.rounded_rectangle((x, y, x + 250, y + 62), radius=30, fill=CYAN)
            draw.polygon(((x + 27, y + 16), (x + 27, y + 46), (x + 51, y + 31)), fill=NAVY)
            draw.text((x + 66, y + 15), f"PLAY {TOTAL_FRAMES / FPS:.0f} s", font=self.fonts["play"], fill=NAVY)
        return np.asarray(canvas)


def build(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "docs/assets/astra_persona_comparison"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "poster.jpg", "astra_persona_comparison.mp4"):
        if (output / name).exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {output / name}; use --overwrite or a fresh output directory")
    cv2.setNumThreads(1)
    rows, sources, configurations = paired_sources(root)
    for row in rows:
        for reference in row["evidence"].values():
            reference_path = repository_path(root, reference["path"])
            actual_sha = sha256(reference_path)
            if reference.get("sha256") and reference["sha256"] != actual_sha:
                raise ValueError(f"Evidence reference SHA-256 mismatch: {reference_path}")
            reference["sha256"] = actual_sha
    readers = []
    try:
        for row in rows:
            readers.append(SourceReader(root, row, DEFAULT_CROP))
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
        helper_path = Path(original.__file__).resolve()
        manifest = {
            "schema": "persona_robot_bench.astra-persona-comparison/1",
            "status": "preview_only" if args.preview_only else "encoding",
            "scope": "Six selected historical development episodes covering every configured persona (A and B) for current release tasks 18, 51, 68; not 100-task rollout coverage, a success-rate estimate, or fresh validation of current main scenes.",
            "model": "gpt-6-astra", "robot": "Unitree G1",
            "selection": {"source_pool": "The unchanged original 16-episode montage selection",
                          "current_task_ids": list(TASK_IDS), "complete_persona_sets_checked": True,
                          "expected_identities": [[task, persona] for task, persona in EXPECTED]},
            "source_manifests": sources, "task_configurations": configurations,
            "public_registry": {"path": "scripts/task_registry.py", "sha256": sha256(root / "scripts/task_registry.py")},
            "output": {"width": WIDTH, "height": HEIGHT, "fps": FPS,
                       "frames": TOTAL_FRAMES, "duration_s": TOTAL_FRAMES / FPS,
                       "intro_hold_frames": INTRO_FRAMES, "body_frames": BODY_FRAMES,
                       "final_hold_frames": OUTRO_FRAMES, "audio": False},
            "edits": {"grid": [2, 3], "columns": "One task per column: 18, 51, 68",
                      "rows": "Persona A above Persona B", "all_tiles_always_visible": True,
                      "source_camera": "existing third-person Overview viewport",
                      "cropping": "The original Overview rectangle [73,118,1287,724] is retained and aspect-fit. Burned-in dashboards, top/bottom text and right-side robot-camera panels are outside this rectangle. No further scene crop, stretch, or content overlay is used.",
                      "retiming": "Each complete original movie interval is independently mapped to the same 36 s body; first and last frames are held for 1.25 s and 2.5 s. Displayed speed is original movie duration / 36 s, rounded to two decimals.",
                      "target_labels": "Persona preference targets from the hashed task config; stamp depths and dwell times are targets rather than measured values.",
                      "no_looping": True, "no_motion_interpolation": True,
                      "no_generated_scene_frames": True, "original_source_files_modified": False,
                      "lossy_recompression": "H.264 libx264 yuv420p"},
            "reproducer": {"path": relative(Path(__file__), root), "sha256": sha256(Path(__file__)),
                           "original_helper": {"path": relative(helper_path, root), "sha256": sha256(helper_path)},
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
        video = output / "astra_persona_comparison.mp4"
        temporary_video = output / ".astra_persona_comparison.encoding.mp4"
        command = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", "-f", "rawvideo",
                   "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
                   "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", args.preset,
                   "-crf", str(args.crf), "-threads", "2", "-maxrate", "12M", "-bufsize", "24M",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary_video)]
        manifest["reproducer"].update({"ffmpeg_version": ffmpeg_version, "ffmpeg_command": command})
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
        # Recheck all inputs before publishing the final named movie/manifest.
        for row in rows:
            if sha256(root / row["source_video"]["path"]) != row["source_video"]["sha256"]:
                raise RuntimeError("A source movie changed during the build")
        for config in configurations:
            for key in ("task_config", "persona_config"):
                if sha256(root / config[key]["path"]) != config[key]["sha256"]:
                    raise RuntimeError("A task configuration changed during the build")
        for source_manifest in sources:
            if sha256(root / source_manifest["path"]) != source_manifest["sha256"]:
                raise RuntimeError("A source manifest changed during the build")
        if (sha256(Path(__file__)) != manifest["reproducer"]["sha256"]
                or sha256(helper_path) != manifest["reproducer"]["original_helper"]["sha256"]):
            raise RuntimeError("A build script changed during the build")
        temporary_video.replace(video)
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
    parser.add_argument("--root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--output", type=Path, help="Default: docs/assets/astra_persona_comparison")
    parser.add_argument("--preview-only", action="store_true")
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
