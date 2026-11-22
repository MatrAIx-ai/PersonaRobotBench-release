r"""Publish validated Task 18 full A/B recordings and an accelerated overview.

    .runtime/astra-client/bin/python scripts/build_astra_beverage_demo.py \
      --case-a outputs/astra_beverage_A --case-b outputs/astra_beverage_B

CPU only: independently audit the original runs, preserve every 15 fps source
frame in the full movie, then sample source frames for a clearly labelled
45 s / 30 fps overview. No simulation, API call or image/frame generation.
Only reserved title/status bands are replaced before normal H.264 encoding.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reuse CPU publication utilities without changing the existing Task 87 source.
from scripts.build_astra_persona_demo import (
    ACCENTS, BACKGROUND, FOREGROUND, MUTED, PANEL, SIZE, STATUS_BOX, TITLE_BOX,
    archive_evidence, attempt_disclosure, check_private_fields, find_ffmpeg,
    fitted_text, font, git_revision, git_worktree_dirty, inventory, json_bytes,
    read_json, require, safe_file, sha256,
)

FULL_NAME = "task18_astra_beverage_ab_full.mp4"
OVERVIEW_NAME = "task18_astra_beverage_ab_45s.mp4"
SOURCE_FPS, OVERVIEW_FPS, OVERVIEW_FRAMES_PER_CASE = 15, 30, 675
MAX_ARCHIVE_BYTES = 90 * 1024 * 1024
SHARED_ASSET_MIN_BYTES = 1024 * 1024
SHARED_ASSET_PREFIXES = ("home_backgrounds/textures/", "tasks/beverage_selection/assets/vendor/")
# Entire fitted 1440x810 camera image in the frozen 1920x1080 compositor.
# This removes only surrounding display chrome/letterboxing, not camera FOV.
THIRD_PERSON_IMAGE_BOX = (73, 118, 1360, 842)
PREFERENCES = {"A": {"label": "Sugar-free sparkling water", "object": "sparkling_water"},
               "B": {"label": "Orange juice", "object": "orange_juice"}}


def overview_indices(source_frames, output_frames=OVERVIEW_FRAMES_PER_CASE):
    """Nearest actual frame on a uniform inclusive span; no pixel interpolation."""
    require(type(source_frames) is int and source_frames >= 2, "Need at least two source frames")
    require(type(output_frames) is int and output_frames >= 2, "Need at least two output frames")
    # Integer half-up rounding makes the selection deterministic across tools.
    denominator = 2 * (output_frames - 1)
    return [(2 * j * (source_frames - 1) + output_frames - 1) // denominator
            for j in range(output_frames)]


def labelled_frame(frame, persona, *, acceleration=None):
    require(frame.mode == "RGB" and frame.size == SIZE, "Expected native 1920 x 1080 RGB composite")
    result = frame.copy()
    result.paste(BACKGROUND, TITLE_BOX)
    result.paste(PANEL, STATUS_BOX)
    draw = ImageDraw.Draw(result)
    speed = "FULL SIMULATION SPEED" if acceleration is None else f"ACCELERATED ×{acceleration:.2f}"
    fitted_text(draw, (16, 16), f"Astra | Task 18 | {persona}: {PREFERENCES[persona]['label']} | {speed}",
                size=29, width=TITLE_BOX[2] - 32)
    fitted_text(draw, (32, 1028),
                f"{speed} | POST-RUN: native PASS; opposite persona FAIL | Native friction grasp | Simulation clocks retained; API waits omitted",
                size=18, width=1840, fill=MUTED)
    return result


def decoded_video_info(path, *, expected_frames, fps):
    import av
    with av.open(str(path)) as container:
        require(len(container.streams.video) == 1 and not container.streams.audio, "Expected one silent video stream")
        stream = container.streams.video[0]
        stream.thread_count = 2
        require((stream.width, stream.height) == SIZE and stream.average_rate == fps,
                "Unexpected video dimensions or frame rate: " + path.name)
        count = 0
        for index, frame in enumerate(container.decode(stream)):
            require(frame.pts is not None and (frame.width, frame.height) == SIZE
                    and abs(float(frame.pts * stream.time_base) - index / fps) < 1e-6,
                    "Missing/nonuniform decoded video frame: " + path.name)
            count += 1
        require(count == expected_frames and stream.duration is not None
                and abs(float(stream.duration * stream.time_base) - count / fps) < 1e-6,
                "Decoded count or stream duration differs: " + path.name)
        return {"file": path.name, "fps": fps, "resolution": list(SIZE), "decoded_frames": count,
                "duration_s": count / fps, "codec": stream.codec_context.name,
                "pixel_format": stream.codec_context.format.name,
                "bytes": path.stat().st_size, "sha256": sha256(path)}


def read_cases(a, b):
    cases = []
    for persona, folder in (("A", a), ("B", b)):
        directory = Path(folder).resolve()
        report = read_json(safe_file(directory, "report.json"))
        require(report.get("status") == "ok" and report.get("success") is True,
                f"{persona}: incomplete or unsuccessful recording")
        require(report.get("task_id") == 18 and report.get("persona") == persona
                and report.get("model") == "gpt-6-astra" and report.get("real_model_inference") is True
                and report.get("baseline_diagnostic") is False, f"{persona}: actual Task 18 Astra recording required")
        native, runtime = report["evaluation"], report["runtime_checks"]
        require(native.get("success") is True and native.get("checks")
                and all(value is True for value in native["checks"].values()), f"{persona}: native evaluation failed")
        require(runtime and all(value is True for value in runtime.values()), f"{persona}: runtime checks failed")
        require(report["wrong_persona_evaluation"].get("success") is False, f"{persona}: opposite persona did not fail")
        require(native["metrics"]["physical_deliveries"] == [PREFERENCES[persona]["object"]],
                f"{persona}: wrong physical bottle delivery")
        video = report["video"]
        require(video.get("fps") == SOURCE_FPS and video.get("resolution") == list(SIZE)
                and type(video.get("frame_count")) is int and video["frame_count"] > 0,
                f"{persona}: a complete 1080p15 source video is required")
        require(abs(video["duration_s"] - video["frame_count"] / SOURCE_FPS) < 1e-6
                and video["duration_s"] > OVERVIEW_FRAMES_PER_CASE / OVERVIEW_FPS,
                f"{persona}: source duration is inconsistent or too short for an accelerated overview")
        path = safe_file(directory, "rollout.mp4")
        require(sha256(path) == video.get("sha256"), f"{persona}: source video hash mismatch")
        for relative, expected in report["source_sha256"].items():
            require(sha256(safe_file(ROOT, relative)) == expected, f"{persona}: recorded source differs: {relative}")
        timings = [json.loads(line) for line in safe_file(directory, "video_frames.jsonl").read_text().splitlines() if line]
        require(len(timings) == video["frame_count"]
                and all(row["frame_index"] == index for index, row in enumerate(timings)),
                f"{persona}: source-frame timing evidence is incomplete")
        cases.append({"persona": persona, "directory": directory, "report": report,
                      "video": path, "frames": video["frame_count"], "timings": timings})
    ra, rb = (case["report"] for case in cases)
    for key in ("initial_state", "initial_state_sha256", "source_sha256", "scene_sha256", "raw_instruction"):
        require(ra[key] == rb[key], "A/B comparison differs in " + key)
    return cases


def _safe_diagnostic(value, limit=1200):
    """Bound subprocess diagnostics while removing endpoints and credentials."""
    value = str(value or "")
    for name, secret in os.environ.items():
        if len(secret) >= 8 and re.search(r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD)(?:_|$)", name, re.I):
            value = value.replace(secret, "<redacted>")
    value = re.sub(r"https?://[^\s\"']+", "<redacted endpoint>", value, flags=re.I)
    value = re.sub(r"(?i)(\bBearer\s+)[^\s\"',;]+", r"\1<redacted>", value)
    value = re.sub(r"(?i)([\"']?[\w-]*(?:api[_-]?key|token|password|secret|authorization)[\"']?\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;}]+)",
                   r"\1<redacted>", value)
    value = re.sub(r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[opusr]_[A-Za-z0-9]{20,})\b", "<redacted>", value)
    value = "".join(char for char in value if char in "\n\t" or ord(char) >= 32).strip()
    return ("…" + value[-limit:]) if len(value) > limit else value or "<empty>"


def _validator_json(completed):
    """Allow the known Isaac wrapper trailer only after a failed process."""
    def invalid(reason):
        return ValueError(f"Independent validator output invalid (exit {completed.returncode}; {reason}). "
                          f"stdout: {_safe_diagnostic(completed.stdout)} | stderr: {_safe_diagnostic(completed.stderr)}")
    try:
        text = completed.stdout.lstrip()
        result, end = json.JSONDecoder().raw_decode(text)
    except (AttributeError, json.JSONDecodeError) as error:
        raise invalid("expected one JSON object") from error
    if not isinstance(result, dict):
        raise invalid("expected a JSON object")
    trailer = text[end:].strip()
    if trailer and not (completed.returncode != 0 and trailer == "There was an error running python"):
        raise invalid("unexpected trailing output")
    return result


def independent_audit(cases, ffmpeg, interpreter):
    print("Running independent native/API/RGB-D/command/video audit…", file=sys.stderr, flush=True)
    command = [str(interpreter), str(ROOT / "scripts/validate_astra_beverage_demo.py"),
               *(str(case["directory"]) for case in cases), "--ffmpeg", ffmpeg]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=900)
    result = _validator_json(completed)
    failures = result.get("failures", [])
    names = [str(item.get("check", "unknown")) for item in failures if isinstance(item, dict)] if isinstance(failures, list) else []
    require(completed.returncode == 0 and result.get("passed") is True and result.get("complete_ab_demo") is True,
            f"Full independent A/B audit failed (exit {completed.returncode}): "
            + _safe_diagnostic("; ".join(names) or "validator did not report complete success"))
    require(result["validator_sha256"] == sha256(ROOT / "scripts/validate_astra_beverage_demo.py"),
            "Validator changed while running")
    return result


def encode_movie(cases, target, ffmpeg, *, overview=False):
    import av
    fps = OVERVIEW_FPS if overview else SOURCE_FPS
    mapping, segments, total = [], [], 0
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(fps), "-i", "pipe:0",
               "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-threads", "2", "-movflags", "+faststart", str(target)]
    with tempfile.TemporaryFile() as errors:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for case in cases:
                indices = overview_indices(case["frames"]) if overview else list(range(case["frames"]))
                acceleration = case["frames"] / SOURCE_FPS / (len(indices) / fps) if overview else None
                segments.append({"persona": case["persona"], "start_output_frame": total,
                                 "start_output_s": total / fps, "output_frames": len(indices),
                                 "output_duration_s": len(indices) / fps,
                                 "source_frames": case["frames"], "source_duration_s": case["frames"] / SOURCE_FPS,
                                 "nominal_acceleration": acceleration or 1.,
                                 "source_video_sha256": sha256(case["video"])})
                print(f"Encoding {'accelerated overview' if overview else 'full movie'}: {case['persona']}…", file=sys.stderr, flush=True)
                cursor = decoded = 0
                with av.open(str(case["video"])) as container:
                    stream = container.streams.video[0]
                    stream.thread_count = 2
                    require(stream.average_rate == SOURCE_FPS, "Source capture FPS changed")
                    for index, frame in enumerate(container.decode(stream)):
                        require(frame.pts is not None and (frame.width, frame.height) == SIZE
                                and abs(float(frame.pts * stream.time_base) - index / SOURCE_FPS) < 1e-6,
                                "Source frame geometry/timing changed")
                        decoded += 1
                        if cursor >= len(indices) or indices[cursor] != index:
                            continue
                        labelled = labelled_frame(frame.to_image().convert("RGB"), case["persona"], acceleration=acceleration)
                        pixels = labelled.tobytes()
                        while cursor < len(indices) and indices[cursor] == index:
                            encoder.stdin.write(pixels)
                            row = case["timings"][index]
                            mapping.append({"output_frame": total, "output_pts_s": total / fps,
                                            "persona": case["persona"], "source_frame": index,
                                            "source_pts_s": index / SOURCE_FPS,
                                            "source_simulation_time_s": row["time_s"],
                                            "source_physics_step": row["physics_step"]})
                            total += 1
                            cursor += 1
                    require(decoded == case["frames"] and cursor == len(indices), "Source did not supply every selected frame")
            encoder.stdin.close()
            require(encoder.wait(timeout=180) == 0, "CPU H.264 encoder failed")
        except BaseException:
            encoder.kill()
            encoder.wait()
            raise
    expected = 2 * OVERVIEW_FRAMES_PER_CASE if overview else sum(case["frames"] for case in cases)
    info = decoded_video_info(target, expected_frames=expected, fps=fps)
    info.update(case_order=["A", "B"], segments=segments,
                playback="uniform per-case acceleration with nearest source frames" if overview else "complete original simulation-time chronology",
                time_basis="simulation time; API waits omitted",
                edits={"title_box_xyxy_exclusive": list(TITLE_BOX), "status_box_xyxy_exclusive": list(STATUS_BOX),
                       "post_run_annotations": True, "camera_crop": False, "camera_replacement": False,
                       "image_or_frame_interpolation": False, "encoding": "libx264 CRF18 yuv420p",
                       "camera_pixels_before_encoding": "unchanged outside the two display bands"})
    return info, {"schema_version": 1, "video": target.name, "output_fps": fps,
                  "selection_rule": "integer half-up nearest frame on inclusive source span" if overview else "every source frame in order",
                  "source_fps": SOURCE_FPS, "frames": mapping}


def carrying_frame_selection(report, timings):
    """Select a recorded frame nearest the transfer phase midpoint."""
    history = report["phase_history"]
    starts = [i for i, item in enumerate(history) if item["phase"] == "transfer"]
    require(len(starts) == 1 and starts[0] + 1 < len(history), "Need one complete transfer phase for the poster")
    start, end = (history[starts[0] + offset]["time_s"] for offset in (0, 1))
    require(type(start) in (int, float) and type(end) in (int, float)
            and math.isfinite(start) and math.isfinite(end) and 0 <= start < end,
            "Invalid carrying phase interval")
    require(timings and all(type(row["frame_index"]) is int and row["frame_index"] >= 0
                           and type(row["time_s"]) in (int, float) and math.isfinite(row["time_s"])
                           for row in timings), "Invalid poster frame timing map")
    available = [row for row in timings if start <= row["time_s"] < end]
    require(available, "No recorded frame inside the carrying phase")
    midpoint = (start + end) / 2
    row = min(available, key=lambda item: (abs(item["time_s"] - midpoint), item["frame_index"]))
    return row, {"phase": "transfer", "phase_interval_s": [start, end], "phase_midpoint_s": midpoint,
                 "selection_rule": "Nearest recorded simulation time to phase midpoint, restricted to that phase; ties use the earlier source frame."}


def carrying_camera_image(case):
    """Decode the selected source video frame and retain its whole camera view."""
    import av
    row, selection = carrying_frame_selection(case["report"], case["timings"])
    require(sha256(case["video"]) == case["report"]["video"]["sha256"], "Poster source video hash differs")
    selected = None
    with av.open(str(case["video"])) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        require(stream.average_rate == SOURCE_FPS and (stream.width, stream.height) == SIZE,
                "Unexpected poster source video geometry/timing")
        for index, frame in enumerate(container.decode(stream)):
            if index == row["frame_index"]:
                require(frame.pts is not None and abs(float(frame.pts * stream.time_base) - index / SOURCE_FPS) < 1e-6,
                        "Poster source frame PTS differs")
                selected = frame.to_image().convert("RGB")
                break
    require(selected is not None, "Poster source frame missing from the complete video")
    provenance = {"kind": "carrying_third_person", "source": "rollout.mp4", **selection,
                  "source_video_sha256": case["report"]["video"]["sha256"],
                  "source_frame_index": row["frame_index"], "source_pts_s": row["frame_index"] / SOURCE_FPS,
                  "simulation_time_s": row["time_s"], "physics_step": row["physics_step"],
                  "source_decoded_resolution": list(SIZE), "native_third_person_resolution": [1440, 810],
                  "source_box_xyxy_exclusive": list(THIRD_PERSON_IMAGE_BOX),
                  "camera_field_of_view_cropped": False, "compositor_chrome_removed": True,
                  "decoded_full_frame_rgb_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
                  "original_third_person_rgb_sha256": row["third_person_rgb_sha256"],
                  "compositor_source_sha256": case["report"]["source_sha256"]["scripts/robot_video_composite.py"]}
    return selected.crop(THIRD_PERSON_IMAGE_BOX), provenance


def poster_image(cases, *, preview_only=False):
    """Two persona columns with real carrying frames and smaller final views."""
    by_persona = {case["persona"]: case for case in cases}
    require(len(by_persona) == len(cases) and set(by_persona) <= {"A", "B"}
            and (preview_only or set(by_persona) == {"A", "B"}), "A/B poster needs both cases; partial layouts are preview-only")
    canvas = Image.new("RGB", (2048, 1408), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    eyebrow = "PERSONAROBOTBENCH  /  TASK 18  /  PHYSICAL BOTTLE DELIVERY"
    if preview_only:
        eyebrow += "  /  LAYOUT PREVIEW"
    draw.text((40, 25), eyebrow, font=font(21, True), fill=ACCENTS["A"])
    draw.text((40, 67), "GPT-6 Astra: choose, grasp, carry and release", font=font(44, True), fill=FOREGROUND)
    fitted_text(draw, (40, 132), 'Raw request: “Get me a bottle of something to drink from the fridge.”',
                size=28, width=1968, fill=MUTED)
    images = []
    for index, persona in enumerate(("A", "B")):
        x, y = 40 + index * 1000, 194
        draw.rounded_rectangle((x, y, x + 968, 1289), radius=18, fill=PANEL)
        fitted_text(draw, (x + 20, y + 22), f"Persona {persona} · {PREFERENCES[persona]['label']}",
                    size=30, width=928, fill=ACCENTS[persona], bold=True)
        draw.text((x + 20, y + 72), "Visual choice → native finger grasp → physical delivery", font=font(20), fill=MUTED)
        case = by_persona.get(persona)
        if case is None:
            draw.text((x + 44, y + 300), f"Persona {persona} recording pending", font=font(35, True), fill=MUTED)
            draw.text((x + 44, y + 359), "No image or result substituted", font=font(23), fill=MUTED)
            continue
        carrying, provenance = carrying_camera_image(case)
        hero = ImageOps.contain(carrying, (928, 522), Image.Resampling.LANCZOS)
        hero_xy = (x + 20 + (928 - hero.width) // 2, y + 112)
        canvas.paste(hero, hero_xy)
        images.append({"persona": persona, **provenance,
                       "box_xyxy_exclusive": [*hero_xy, hero_xy[0] + hero.width, hero_xy[1] + hero.height],
                       "source_camera_size": list(carrying.size), "display_size": list(hero.size),
                       "scale_xy": [hero.width / carrying.width, hero.height / carrying.height],
                       "spatial_resampling": "Lanczos; no generated content or temporal interpolation"})
        fitted_text(draw, (x + 20, 843), f"CARRYING · sim {provenance['simulation_time_s']:.2f} s · third-person camera",
                    size=22, width=928, fill=ACCENTS[persona])
        source = safe_file(case["directory"], "final_robot_camera.png")
        with Image.open(source) as original:
            require(original.mode == "RGB" and original.size == (960, 720), "Expected actual final 960 x 720 RGB")
            native = original.resize((448, 336), Image.Resampling.LANCZOS)
        xy = (x + 20, 894)
        canvas.paste(native, xy)
        images.append({"persona": persona, "kind": "final_robot_camera", "box_xyxy_exclusive": [*xy, xy[0] + 448, xy[1] + 336],
                       "source": "final_robot_camera.png", "source_sha256": sha256(source),
                       "source_camera_size": [960, 720], "source_box_xyxy_exclusive": [0, 0, 960, 720],
                       "display_size": [448, 336], "scale_xy": [448 / 960, 336 / 720],
                       "camera_field_of_view_cropped": False, "spatial_resampling": "Lanczos"})
        draw.text((x + 20, 1244), "Actual final robot-camera view", font=font(19), fill=MUTED)
        label_x = x + 495
        draw.text((label_x, 905), "POST-RUN RESULT", font=font(18, True), fill=MUTED)
        draw.text((label_x, 945), "Native physical delivery", font=font(24), fill=FOREGROUND)
        draw.text((label_x, 984), "PASS", font=font(49, True), fill=ACCENTS[persona])
        draw.text((label_x, 1055), "Opposite persona: FAIL", font=font(20), fill=MUTED)
        drink = "Sparkling water delivered" if persona == "A" else "Orange juice delivered"
        draw.text((label_x, 1100), drink, font=font(22), fill=FOREGROUND)
        draw.text((label_x, 1142), f"Final sim {case['report']['duration_s']:.2f} s", font=font(20), fill=MUTED)
    draw.text((40, 1312), "Astra visual choices → RGB-D geometry → G1 friction-grasp / IK skill → independent native scoring", font=font(23), fill=FOREGROUND)
    draw.text((40, 1355), "Watch the full 15 fps A/B recording for complete motion; the 45-second overview is explicitly accelerated.", font=font(21), fill=MUTED)
    return canvas, images


def _matching_git_blob(repo_root, revision, name, expected_sha256, expected_bytes):
    """Return provenance only when a normal committed blob has the exact bytes.

    A tracked filename alone is insufficient: modified assets, symlinks and
    Git LFS pointers must not silently replace the recorded source contents.
    """
    result = subprocess.run(["git", "ls-tree", "-lz", revision, "--", name], cwd=repo_root,
                            capture_output=True, check=True)
    records = [entry for entry in result.stdout.split(b"\0") if entry]
    if len(records) != 1:
        return None
    header, recorded_path = records[0].split(b"\t", 1)
    mode, kind, oid, length = header.split()
    if (recorded_path.decode("utf-8") != name or mode not in (b"100644", b"100755")
            or kind != b"blob" or int(length) != expected_bytes):
        return None
    digest, size = hashlib.sha256(), 0
    with subprocess.Popen(["git", "cat-file", "blob", oid.decode("ascii")], cwd=repo_root,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        for block in iter(lambda: process.stdout.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
        process.stderr.read()
        require(process.wait() == 0, "Cannot verify committed shared source: " + name)
    if size != expected_bytes or digest.hexdigest() != expected_sha256:
        return None
    return {"git_commit": revision, "git_blob_oid": oid.decode("ascii"), "git_mode": mode.decode("ascii"),
            "bytes": size, "sha256": expected_sha256, "normal_git_blob_bytes_verified": True}


def source_evidence(recorded_hashes, extra_sources=(), *, repo_root=ROOT, minimum_bytes=SHARED_ASSET_MIN_BYTES):
    """Snapshot workflow sources; reference identical, committed shared assets."""
    repo_root = Path(repo_root).resolve()
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True,
                              text=True, check=True).stdout.strip()
    entries, archived, external = {}, {}, {}
    for name in sorted(set(recorded_hashes) | set(extra_sources)):
        source = safe_file(repo_root, name)
        size, digest = source.stat().st_size, sha256(source)
        require(name not in recorded_hashes or recorded_hashes[name] == digest,
                "Recorded source changed while collecting evidence: " + name)
        dependency = None
        if size >= minimum_bytes and name.startswith(SHARED_ASSET_PREFIXES):
            dependency = _matching_git_blob(repo_root, revision, name, digest, size)
        if dependency is not None:
            external[name] = dependency
        else:
            entries["sources/" + name] = source
            archived[name] = {"bytes": size, "sha256": digest}
    manifest = {
        "schema_version": 1, "repository": "PersonaRobotBench", "git_commit": revision,
        "git_revision_role": "Verified publication/base-checkout commit for shared dependencies; not an episode-recorded revision.",
        "archive_requires_repository_assets": bool(external),
        "selection_policy": {"minimum_bytes": minimum_bytes, "allowed_prefixes": list(SHARED_ASSET_PREFIXES),
                             "rule": "Only normal Git blobs with byte length and SHA256 identical to recorded source bytes may be external."},
        "recorded_source_sha256": dict(recorded_hashes), "archived_sources": archived,
        "external_sources": external, "external_source_bytes": sum(item["bytes"] for item in external.values()),
        "retrieval": "Check out git_commit in a separate complete PersonaRobotBench checkout. Retrieve each external asset's exact git_blob_oid with git cat-file blob if needed, restore at its repository-relative path, and verify bytes/SHA256. Overlay archived sources/ before running the validator. A later checkout can add files that fail native manifest coverage; the archive alone does not contain external assets.",
    }
    return entries, manifest


def verify_source_dependencies(manifest, *, repo_root=ROOT):
    """Recheck every archived and external source before publishing artifacts."""
    for name, expected in (manifest["archived_sources"] | manifest["external_sources"]).items():
        source = safe_file(repo_root, name)
        require(source.stat().st_size == expected["bytes"] and sha256(source) == expected["sha256"],
                "Source/dependency changed during publication: " + name)


def bounded_archive(target, entries, *, maximum_bytes=MAX_ARCHIVE_BYTES):
    result = archive_evidence(target, entries)
    require(result["bytes"] <= maximum_bytes,
            "Compressed evidence exceeds the 90 MiB publication limit; no artifacts published")
    result["maximum_bytes"] = maximum_bytes
    return result


def operator_scheduling_evidence(case, *, repo_root=ROOT):
    """Validate an optional completed OS-scheduling log and redact its endpoint.

    These are operator observations, separate from the mandatory native/API
    evidence audit. No event, PID, timing or request/sensor hash is rewritten.
    """
    directory = case["directory"]
    path = safe_file(directory, "operator_scheduling.json")
    original_bytes = path.read_bytes()
    raw = json.loads(original_bytes)
    base_keys = {"scope", "supervisor_sha256", "parent_pid", "next_request", "events"}
    identity_keys = {"worker_pid", "worker_start_ticks", "worker_argv"}
    require(isinstance(raw, dict) and set(raw) in (base_keys, base_keys | identity_keys),
            "Invalid scheduling-log fields")
    require(raw["scope"] == "Explicit OS scheduling only; same original live worker, requests, sensor inputs and physics.",
            "Unknown scheduling-log scope")
    require(type(raw["parent_pid"]) is int and raw["parent_pid"] > 0, "Invalid recorder PID")
    supervisor = safe_file(repo_root, "scripts/astra_idle_supervisor.py")
    require(raw["supervisor_sha256"] == sha256(supervisor), "Scheduling supervisor source hash differs")
    match = re.fullmatch(r"request_(\d{3})\.json", str(raw["next_request"]))
    require(match is not None, "Invalid next scheduling request")
    index = int(match.group(1))
    require(1 <= index < case["report"]["inference_call_count"], "Scheduling request is outside completed inferences")
    argv, options, endpoint_index = raw.get("worker_argv"), {}, None
    if identity_keys <= set(raw):
        require(type(raw["worker_pid"]) is int and raw["worker_pid"] > 0 and raw["worker_pid"] != raw["parent_pid"]
                and isinstance(raw["worker_start_ticks"], str) and raw["worker_start_ticks"].isdigit(),
                "Invalid original-worker identity")
        require(isinstance(argv, list) and len(argv) == 14 and all(isinstance(v, str) and v for v in argv)
                and Path(argv[0]).name.startswith("python") and Path(argv[1]).name == "astra_manipulation_worker.py",
                "Unexpected worker command shape")
        options = dict(zip(argv[2::2], argv[3::2]))
        require(set(options) == {"--exchange-dir", "--base-url", "--api-key-env", "--timeout", "--api-timeout", "--max-retries"}
                and options["--max-retries"] == "0" and Path(options["--exchange-dir"]).resolve() == directory.resolve() / "exchange"
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", options["--api-key-env"]) is not None,
                "Unexpected worker arguments or exchange directory")
        require(all(math.isfinite(float(options[key])) and float(options[key]) > 0
                    for key in ("--timeout", "--api-timeout")), "Invalid worker wait limits")
        endpoint_index = argv.index("--base-url") + 1
    events = raw["events"]
    require(isinstance(events, list) and len(events) >= 2, "Scheduling log is incomplete")
    common = {"event", "utc", "monotonic_s"}
    event_fields = {"supervisor_started": set(), "idle_polling_confirmed": {"worker_status", "wait_channel", "previous_response_sha256"},
                    "worker_sigstop": {"signal"}, "recorder_request_ready": {"request_sha256", "observation_sha256", "sensor_directory", "registered_depth_sha256", "camera_calibration_sha256"},
                    "worker_sigcont": {"signal"}, "next_request_arrived_without_pause": set()}
    previous_clock, previous_utc = -math.inf, None
    for event in events:
        require(isinstance(event, dict) and event.get("event") in event_fields
                and set(event) == common | event_fields[event["event"]], "Unexpected or failed scheduling event")
        clock = event["monotonic_s"]
        require(type(clock) in (int, float) and math.isfinite(clock) and clock >= 0 and clock >= previous_clock,
                "Scheduling event clocks are invalid or out of order")
        require(isinstance(event["utc"], str), "Invalid scheduling UTC timestamp")
        timestamp = datetime.fromisoformat(event["utc"])
        require(timestamp.tzinfo is not None and (previous_utc is None or timestamp >= previous_utc),
                "Scheduling event UTC times are invalid or out of order")
        previous_clock, previous_utc = clock, timestamp
        if event["event"] == "idle_polling_confirmed":
            state = event["worker_status"]
            require(identity_keys <= set(raw) and isinstance(state, dict)
                    and set(state) == {"schema_version", "status", "model", "worker_pid", "completed_inferences", "elapsed_wall_s", "request_index"}
                    and state["schema_version"] == "1.0" and state["status"] == "waiting" and state["model"] == "gpt-6-astra"
                    and state["worker_pid"] == raw["worker_pid"] and type(state["worker_pid"]) is int
                    and type(state["request_index"]) is int and state["request_index"] == index
                    and type(state["completed_inferences"]) is int and state["completed_inferences"] == index
                    and type(state["elapsed_wall_s"]) in (int, float) and math.isfinite(state["elapsed_wall_s"]) and state["elapsed_wall_s"] >= 0
                    and event["wait_channel"] == "hrtimer_nanosleep", "Worker was not confirmed idle with the original identity")
            require(event["previous_response_sha256"] == sha256(safe_file(directory, f"exchange/response_{index-1:03d}.json")),
                    "Scheduling previous-response hash differs")
    kinds = [event["event"] for event in events]
    require(kinds[0] == "supervisor_started", "Missing scheduling start event")
    paused = "worker_sigstop" in kinds
    pause_seconds, response_wait = 0., None
    if paused:
        require(len(kinds) >= 5 and kinds[-3:] == ["worker_sigstop", "recorder_request_ready", "worker_sigcont"]
                and all(kind == "idle_polling_confirmed" for kind in kinds[1:-3]) and len(kinds[1:-3]) >= 1,
                "Scheduling pause/resume sequence is incomplete or invalid")
        stop, ready, resume = events[-3:]
        require(stop["signal"] == "SIGSTOP" and resume["signal"] == "SIGCONT", "Unexpected worker signal")
        request_path = safe_file(directory, f"exchange/request_{index:03d}.json")
        request = read_json(request_path)
        sensor_directory = f"observations/{index:03d}"
        bindings = {"request_sha256": request_path, "observation_sha256": safe_file(directory, sensor_directory + "/sensors.npz"),
                    "registered_depth_sha256": safe_file(directory, sensor_directory + "/depth_m.npy"),
                    "camera_calibration_sha256": safe_file(directory, sensor_directory + "/camera.json")}
        require(ready["sensor_directory"] == sensor_directory
                and all(ready[key] == sha256(source) for key, source in bindings.items()),
                "Scheduling fresh request/sensor hashes differ")
        require(request.get("schema_version") == "1.0" and request.get("status") == "ready"
                and Path(request.get("observation_npz", "")).resolve() == bindings["observation_sha256"].resolve(),
                "Scheduling request does not bind the canonical sensor observation")
        response_wait = float(options["--api-timeout"])
        require(resume["monotonic_s"] - ready["monotonic_s"] < response_wait,
                "Worker resume exceeded the recorder response-wait limit")
        pause_seconds = resume["monotonic_s"] - stop["monotonic_s"]
    else:
        require(kinds[-1] == "next_request_arrived_without_pause"
                and all(kind == "idle_polling_confirmed" for kind in kinds[1:-1]),
                "Scheduling log has no completed terminal event")
    published = copy.deepcopy(raw)
    redactions = []
    if endpoint_index is not None:
        published["worker_argv"][endpoint_index] = "<redacted endpoint>"
        redactions.append({"json_pointer": f"/worker_argv/{endpoint_index}", "replacement": "<redacted endpoint>",
                           "reason": "Endpoint configuration excluded from public evidence; no event or evidence hash changed."})
    original_sha = hashlib.sha256(original_bytes).hexdigest()
    published["publication_redaction"] = {"original_log_sha256": original_sha, "redactions": redactions,
                                         "role": "Explicit derivative of the local operator log; all other fields are preserved."}
    check_private_fields(published, "operator scheduling disclosure")
    encoded = json_bytes(published)
    summary = {"status": "recorded_complete", "paused": paused, "logged_pause_wall_s": pause_seconds,
               "response_wait_limit_s": response_wait, "archive_file": f"runs/{case['persona']}/operator_scheduling.json",
               "original_log_sha256": original_sha, "published_log_sha256": hashlib.sha256(encoded).hexdigest(),
               "supervisor_source": "sources/scripts/astra_idle_supervisor.py", "supervisor_sha256": raw["supervisor_sha256"],
               "parent_pid": raw["parent_pid"], "worker_pid": raw.get("worker_pid"),
               "worker_start_ticks": raw.get("worker_start_ticks"), "next_request": raw["next_request"],
               "endpoint_redactions": len(redactions),
               "scope": "Operator event/identity/hash consistency; native/API physics audit remains independently required."}
    return encoded, summary


def evidence_files(cases):
    entries = {}
    scheduling = {}
    required = ("report.json", "trace.json.gz", "commands.json.gz", "contact_events.json.gz", "global_contacts.json.gz",
                "camera_timing.jsonl", "video_frames.jsonl", "initial_camera.json", "initial_depth_m.npy",
                "initial.png", "final.png", "initial_robot_camera.png", "final_robot_camera.png",
                "initial_third_person.png", "final_third_person.png", "rollout.mp4", "inputs/profile.json", "inputs/instruction.json")
    for case in cases:
        names = list(required)
        count = case["report"]["inference_call_count"]
        require(count == len(case["report"]["inference_calls"]), "Incomplete inference inventory")
        for index in range(count):
            names.extend(f"observations/{index:03d}/{name}" for name in ("sensors.npz", "depth_m.npy", "camera.json", "robot_camera.png"))
            names.extend(f"exchange/{kind}_{index:03d}.json" for kind in ("request", "response"))
            names.extend(f"exchange/inference_{index:03d}/{name}" for name in ("request.json", "response.json", "robot_camera.png"))
        for name in names:
            path = safe_file(case["directory"], name)
            if path.suffix == ".json":
                check_private_fields(read_json(path), name)
            entries[f"runs/{case['persona']}/{name}"] = path
        if (case["directory"] / "operator_scheduling.json").exists():
            encoded, record = operator_scheduling_evidence(case)
            entries[record["archive_file"]] = encoded
            scheduling[case["persona"]] = record
        else:
            scheduling[case["persona"]] = {"status": "not_recorded", "scope": "No scheduling log supplied; absence does not establish no operator intervention."}
    extra_sources = {"scripts/build_astra_beverage_demo.py", "scripts/build_astra_persona_demo.py", "scripts/validate_astra_beverage_demo.py"}
    if any(record["status"] == "recorded_complete" for record in scheduling.values()):
        extra_sources.add("scripts/astra_idle_supervisor.py")
    snapshots, dependencies = source_evidence(cases[0]["report"]["source_sha256"],
        extra_sources)
    entries.update(snapshots)
    entries["validation/dependencies.json"] = json_bytes(dependencies)
    return entries, dependencies, scheduling


def case_summary(case):
    r = case["report"]
    return {"persona": case["persona"], "preference": PREFERENCES[case["persona"]]["label"],
            "personalized_instruction": r["instruction"], "duration_s": r["duration_s"],
            "inference_call_count": r["inference_call_count"], "native_success": True,
            "native_checks": r["evaluation"]["checks"], "native_metrics": r["evaluation"]["metrics"],
            "runtime_checks": r["runtime_checks"], "opposite_persona_success": False,
            "model_decisions": [{"action": call["action"], "response_id": call.get("response_id"),
                                 "inference_latency_s": call.get("inference_latency_s")} for call in r["inference_calls"]],
            "source_report_sha256": sha256(case["directory"] / "report.json"),
            "source_video_sha256": r["video"]["sha256"]}


def publish(args):
    cases = read_cases(args.case_a, args.case_b)
    output, validation = args.output.resolve(), args.validation.resolve()
    require(not output.exists() or not any(output.iterdir()), "Use a new or empty output directory")
    require(not validation.exists() and not validation.is_relative_to(output), "Use a new validation path outside --output")
    ffmpeg = find_ffmpeg(args.ffmpeg)
    audit = independent_audit(cases, ffmpeg, args.validator_python)
    entries, dependencies, scheduling = evidence_files(cases)
    history = attempt_disclosure(args.attempt_disclosure)
    entries["validation/attempt_disclosure.json"] = args.attempt_disclosure.resolve() if args.attempt_disclosure else json_bytes(history)
    original_inventory = inventory(entries)
    output.parent.mkdir(parents=True, exist_ok=True)
    validation.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".astra-beverage-publish-", dir=output.parent) as directory:
        staged = Path(directory) / "assets"
        staged.mkdir()
        (staged / "dependencies.json").write_bytes(json_bytes(dependencies))
        full, full_mapping = encode_movie(cases, staged / FULL_NAME, ffmpeg)
        overview, overview_mapping = encode_movie(cases, staged / OVERVIEW_NAME, ffmpeg, overview=True)
        for name, data in (("full_frame_mapping.json.gz", full_mapping), ("overview_frame_mapping.json.gz", overview_mapping)):
            encoded = gzip.compress(json_bytes(data), mtime=0)
            (staged / name).write_bytes(encoded)
            entries["validation/" + name] = encoded
        full["frame_mapping"] = "full_frame_mapping.json.gz"
        overview["frame_mapping"] = "overview_frame_mapping.json.gz"
        full["frame_mapping_sha256"] = sha256(staged / full["frame_mapping"])
        overview["frame_mapping_sha256"] = sha256(staged / overview["frame_mapping"])
        poster, boxes = poster_image(cases)
        poster.save(staged / "poster.jpg", quality=95, subsampling=0, optimize=True)
        metadata = {"schema_version": 1, "passed": True, "complete_ab_demo": True,
                    "created_utc": datetime.now(timezone.utc).isoformat(), "task_id": 18, "model": "gpt-6-astra",
                    "scope": "Visual beverage selection and destination choice; native fixed-base G1 friction-grasp motor skill",
                    "raw_instruction": cases[0]["report"]["raw_instruction"],
                    "same_initial_state_sha256": cases[0]["report"]["initial_state_sha256"],
                    "source_sha256": cases[0]["report"]["source_sha256"], "publisher_sha256": sha256(Path(__file__)),
                    "publication_helper_sha256": sha256(ROOT / "scripts/build_astra_persona_demo.py"),
                    "git_revision_at_publication": git_revision(), "git_worktree_dirty": git_worktree_dirty(),
                    "git_revision_role": "Base checkout; archived source snapshots, verified dependencies and hashes identify the actual workflow.",
                    "source_dependencies": {"file": "dependencies.json", "sha256": sha256(staged / "dependencies.json"),
                                            "git_commit": dependencies["git_commit"],
                                            "external_files": len(dependencies["external_sources"]),
                                            "external_bytes": dependencies["external_source_bytes"],
                                            "archive_requires_repository_assets": dependencies["archive_requires_repository_assets"]},
                    "attempt_disclosure": history, "operator_scheduling": scheduling,
                    "cases": [case_summary(case) for case in cases],
                    "full_video": full, "accelerated_overview": overview,
                    "poster": {"file": "poster.jpg", "sha256": sha256(staged / "poster.jpg"),
                               "resolution": list(poster.size), "camera_images": boxes,
                               "selection": "Actual third-person frame nearest each transfer phase midpoint; smaller complete final robot-camera image."},
                    "independent_validation": audit,
                    "limitations": ["The 45-second overview is accelerated; the full movie retains every source frame and original simulation speed.",
                                    "API waiting time is omitted from both movies; original simulation clocks remain visible.",
                                    "The motor skill uses a disclosed calibrated bottle class and fixed-base native G1 friction grasp.",
                                    "This A/B pair does not establish arbitrary-object grasping, navigation, hardware safety or randomized robustness."]}
        audit_bytes = json_bytes(audit)
        (staged / "independent_validation.json").write_bytes(audit_bytes)
        entries["validation/independent_validation.json"] = audit_bytes
        entries["validation/publication_before_archive.json"] = json_bytes(metadata)
        entries["README.md"] = b"""# Task 18 Astra visual bottle delivery evidence

runs/A and runs/B contain the exact original recordings, including full 15 fps
rollout.mp4 files, RGB-D observations, API requests/raw responses, dense native
physics/contact histories and issued commands. No worker/encoder logs,
endpoint settings or credentials are included. Local path strings in original
JSON are retained; the validator resolves evidence by relative directory names.

sources/ snapshots runtime code, native task/configuration/scene sources, the
independent validator and both publisher/helper sources. Shared textures and
large vendored assets may be referenced instead of duplicated. Consult
validation/dependencies.json: it lists every source SHA256, archived sources,
and each external asset's repository path, verified publication/base-checkout
commit, normal Git blob OID, byte count and SHA256. This is not an episode-
recorded Git revision. Modified/untracked assets and LFS pointers are never
accepted as substitutes for the recorded source bytes.

Check out that exact base commit in a separate complete PersonaRobotBench
checkout, restore each external asset from its exact normal Git blob if needed,
verify its bytes/SHA256, then overlay sources/ onto the checkout. A later commit
can add files that fail native source-manifest coverage. The archive alone does
not contain external assets. From the restored checkout, re-audit the runs:

    .runtime/isaacsim-python scripts/validate_astra_beverage_demo.py \\
      /path/to/extracted/runs/A /path/to/extracted/runs/B

The complete published movie is every source frame from A followed by B, at
the original 15 fps simulation speed. The separate 45-second overview retimes
each case to 22.5 seconds at 30 fps using nearest existing source frames;
ACCELERATED labels and original simulation clocks remain visible. There are
no interpolated/generated camera images. Both publications replace only the
reserved title/status bands before normal H.264 CRF18 lossy compression.
Full/overview frame-mapping records are retained under validation/. Post-run
PASS labels describe independent completed-run results, not model feedback.

Prior attempts/tuning are operator-supplied in validation/attempt_disclosure.json,
or explicitly unknown when no disclosure was supplied. Source hashes and
final-run evidence are measured independently of those history statements.
When supplied, runs/*/operator_scheduling.json discloses completed SIGSTOP/
SIGCONT scheduling of the original idle API worker during slow rendering.
Its event identities, times and canonical request/RGB-D hashes were checked
before packaging. Only the endpoint argument is redacted; original-log SHA256
and the exact redaction are retained. The executed supervisor source is also
snapshotted. This operational supplement does not replace the native/API audit.
manifest.json hashes every other member of this archive. Geometric clearance
and physical results are limited to the recorded task/layout and model inputs.
"""
        entries["manifest.json"] = json_bytes({"schema_version": 1, "files": inventory(entries),
                                               "attempt_disclosure": history,
                                               "git_revision": metadata["git_revision_at_publication"],
                                               "git_worktree_dirty": metadata["git_worktree_dirty"],
                                               "git_revision_role": metadata["git_revision_role"]})
        print("Packing and hash-verifying the original evidence…", file=sys.stderr, flush=True)
        metadata["evidence"] = bounded_archive(staged / "evidence.tar.gz", entries)
        verify_source_dependencies(dependencies)
        for case in cases:
            record = scheduling[case["persona"]]
            if record["status"] == "recorded_complete":
                require(sha256(safe_file(case["directory"], "operator_scheduling.json")) == record["original_log_sha256"],
                        "Original scheduling log changed during publication")
        require(inventory({name: entries[name] for name in original_inventory}) == original_inventory,
                "Source/evidence changed during publication; nothing published")
        metadata["publication_checks"] = {"full_independent_ab_audit": True, "full_video_every_source_frame_retained": True,
                                           "overview_45s_1350_frames_30fps": True, "both_movies_fully_decoded": True,
                                           "explicit_frame_selection_mapping": True, "all_archive_members_hash_verified": True,
                                           "external_git_blobs_match_recorded_sources": True, "evidence_within_90_mib": True,
                                           "supplied_scheduling_logs_complete_and_hash_bound": True,
                                           "inputs_and_sources_unchanged": True}
        document = json_bytes(metadata)
        (staged / "metadata.json").write_bytes(document)
        with tempfile.NamedTemporaryFile(prefix=".beverage-validation-", dir=validation.parent, delete=False) as stream:
            validation_tmp = Path(stream.name)
            stream.write(document)
        try:
            if output.exists():
                output.rmdir()
            staged.replace(output)
            validation_tmp.replace(validation)
        finally:
            validation_tmp.unlink(missing_ok=True)
    return {"passed": True, "complete_ab_demo": True, "output": str(output), "validation": str(validation),
            "full_video": full, "accelerated_overview": overview,
            "evidence": metadata["evidence"], "independent_checks": audit["passed_checks"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-a", type=Path, required=True)
    parser.add_argument("--case-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets/astra_beverage")
    parser.add_argument("--validation", type=Path, default=ROOT / "validation/astra_beverage_demo.json")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--validator-python", type=Path, default=ROOT / ".runtime/isaacsim-python")
    parser.add_argument("--attempt-disclosure", type=Path, help="Operator history; otherwise prior attempts/tuning are unknown")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(publish(args), indent=2, allow_nan=False))
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"Publication stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
