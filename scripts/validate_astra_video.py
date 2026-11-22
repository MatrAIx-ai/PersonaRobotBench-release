#!/usr/bin/env python3
"""CPU-only independent validation/publication for a completed Astra recording."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import statistics
import subprocess

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from scripts.repository_paths import repository_path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def require(value, message):
    if not value:
        raise AssertionError(message)


def rgb(source):
    return np.asarray(Image.open(source).convert("RGB"))


def fresh(capture, step, timestamp):
    require(capture["capture_source"] == "fresh_replicator_graph", "Unknown capture source")
    require(capture["episode_physics_step"] == step, "Wrong capture episode physics step")
    require(abs(capture["time_s"] - timestamp) < 1e-8, "Wrong capture timestamp")
    require(capture["physics_steps_added_by_capture"] == 0, "Capture advanced physics")
    require(capture["dispatcher_compute_after"] > capture["dispatcher_compute_before"], "Stale render graph")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--publish", action="store_true", help="Copy the validated video, preview and contact sheet into docs/assets/astra")
    parser.add_argument("--ffmpeg", type=Path, help="FFmpeg executable; defaults to .runtime/video_tools.json")
    args = parser.parse_args()
    out = args.output.resolve()
    report = read(out / "recording_report.json")
    require(report["status"] == "ok", "Recording must have finished successfully")
    require(report["task"] == 1, "This validator expects Task 1")
    require(report["model"] == "gpt-6-astra", "Unexpected model")
    require(report["actions_applied_to_robot"] is True, "No executed physical actions")
    video = Path(report["video"]["path"])
    require(video.parent == out, "Unexpected video location")
    require(sha(video) == report["video"]["sha256"], "Video hash mismatch")
    require(report["physics_hz"] == 300, "Unexpected physics frequency")
    require(report["video"]["frame_count"] == 900, "Recording did not write 900 frames")
    for path, digest in report["source_sha256"].items():
        require(sha(repository_path(path, ROOT)) == digest, "Source changed since recording: " + path)
    require(sha(repository_path(report["scene"], ROOT)) == report["scene_sha256"], "Scene changed since recording")

    # Container metadata is read without a decoder or GPU. FFmpeg below decodes
    # every frame on CPU and independently reports its total frame count.
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        metadata = {"codec": stream.codec_context.name, "profile": stream.codec_context.profile,
                    "width": stream.width, "height": stream.height, "pixel_format": stream.pix_fmt,
                    "fps": float(stream.average_rate), "frame_count": stream.frames,
                    "duration_s": float(stream.duration * stream.time_base)}
    require(metadata["codec"] == "h264" and metadata["pixel_format"] == "yuv420p", "Unexpected video encoding")
    require((metadata["width"], metadata["height"]) == (1920, 1080), "Unexpected resolution")
    require(metadata["fps"] == 30 and metadata["frame_count"] == 900 and metadata["duration_s"] == 30,
            "Video is not exactly 30 seconds / 900 frames / 30 fps")
    ffmpeg = str(args.ffmpeg.resolve()) if args.ffmpeg else read(ROOT / ".runtime/video_tools.json")["ffmpeg"]
    decode = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-threads", "2",
        "-i", str(video), "-map", "0:v:0", "-progress", "pipe:1", "-nostats", "-f", "null", "-"],
        capture_output=True, text=True, check=True, timeout=180)
    require(not decode.stderr.strip(), "FFmpeg reported a decode error")
    progress = dict(line.split("=", 1) for line in decode.stdout.splitlines() if "=" in line)
    require(progress.get("progress") == "end" and int(progress["frame"]) == 900, "FFmpeg did not decode all frames")

    with np.load(out / "robot_motion.npz", allow_pickle=False) as motion:
        names = motion["joint_names"].tolist()
        timestamps = motion["time_s"].copy()
        actual = motion["joint_positions_rad"].copy()
        targets = motion["commanded_joint_targets_rad"].copy()
    require(names == report["joint_names"] and len(names) == len(set(names)) == 43, "Joint metadata mismatch")
    require(actual.shape == targets.shape == (900, 43), "Unexpected trajectory shape")
    require(timestamps.shape == (900,) and np.isfinite(actual).all() and np.isfinite(targets).all(), "Invalid joint data")
    require(np.allclose(timestamps, np.arange(1, 901) / 30, atol=1e-10), "Invalid trajectory timestamps")
    limits = np.array([report["joint_limits_rad"][name] for name in names])
    require(np.all(targets >= limits[:, 0] - 1e-6) and np.all(targets <= limits[:, 1] + 1e-6), "Executed target exceeded joint limits")
    controlled = report["executed_joint_names"]
    controlled_indices = np.array([names.index(name) for name in controlled])
    leg_indices = np.array([i for i, name in enumerate(names) if any(word in name for word in ("hip_", "knee_", "ankle_"))])
    require(len(controlled) == 31 and len(leg_indices) == 12, "Unexpected actuator partition")
    require(float(np.max(np.ptp(targets[:, leg_indices], axis=0))) == 0., "Leg targets changed")
    slew = report["position_target_slew_limit_rad_s"]
    require(slew == .8, "Unexpected slew limit")
    observed_slew = float(np.max(np.abs(np.diff(targets, axis=0)) / np.diff(timestamps)[:, None]))
    require(observed_slew <= slew + .0001, "Executed target violated slew limit")
    excursions = np.ptp(np.vstack([report["initial_joint_positions_rad"], actual]), axis=0)
    require(float(excursions[controlled_indices].max()) > .02, "No meaningful measured physical robot motion")

    traces = rows(out / "action_execution.jsonl")
    calls = report["inference_calls"]
    require(len(calls) == len(traces) == report["inference_call_count"], "Inference counts disagree")
    require(sum(call["executed_physics_steps"] for call in calls) == 9000, "Incomplete physical execution")
    require(len(set(call["response_id"] for call in calls)) == len(calls), "Duplicate provider response IDs")
    latencies, response_ids, usage_totals, previous_bounded, clipped_count = [], [], {}, None, 0
    call_evidence = []
    for index, (call, trace) in enumerate(zip(calls, traces)):
        label = f"Inference {index}"
        require(call["index"] == trace["call"] == index, label + " index mismatch")
        response = read(out / "exchange" / f"response_{index:03d}.json")
        request = read(out / "exchange" / f"request_{index:03d}.json")
        raw = read(response["raw_response_json"])
        body = read(response["request_json"])
        require(response["status"] == "ok" and raw["status"] == "completed" and not raw.get("error"), label + " failed")
        require(call["model"] == response["model"] == raw["model"] == body["model"] == "gpt-6-astra", label + " model mismatch")
        require(call["response_id"] == response["response_id"] == raw["id"], label + " response ID mismatch")
        require(call["request_id"] == response["request_id"] == request["request_id"], label + " request ID mismatch")
        camera_side = call["third_person_camera_side"]
        require(camera_side in ("left", "right"), label + " unknown third-person camera side")
        require(call["third_person_camera_eye"] == [-1.65 if camera_side == "left" else 1.65, -2.1, 1.7],
                label + " unexpected third-person camera location")
        texts = [content["text"] for item in raw["output"] if item.get("type") == "message"
                 for content in item.get("content", []) if content.get("type") == "output_text"]
        require(len(texts) == 1, label + " did not return exactly one structured output")
        action = json.loads(texts[0])
        require(action == response["action"] == trace["model_action"], label + " action is not the raw model action")
        require(action["intent"] == call["intent"] and action["done"] == call["done"], label + " action summary mismatch")
        supplied = {item["joint"]: item["position_rad"] for item in action["joint_targets_rad"]}
        require(len(supplied) == len(action["joint_targets_rad"]) and set(supplied) <= set(controlled), label + " invalid actuator command")
        raw_target = np.asarray(trace["raw_joint_targets_rad"], dtype=np.float32)
        bounded = np.asarray(trace["bounded_joint_targets_rad"], dtype=np.float32)
        if previous_bounded is not None:
            expected = previous_bounded.copy()
            for name, value in supplied.items():
                expected[names.index(name)] = value
            require(np.array_equal(expected, raw_target), label + " did not preserve omitted targets")
        for name, value in supplied.items():
            require(raw_target[names.index(name)] == np.float32(value), label + " executed target differs from raw model value")
        require(np.array_equal(bounded, np.clip(raw_target, limits[:, 0], limits[:, 1]).astype(np.float32)), label + " incorrect joint limit clipping")
        clipped_count += int(np.count_nonzero(raw_target != bounded))
        previous_bounded = bounded

        with np.load(request["observation_npz"], allow_pickle=False) as observation:
            sensor_rgb = observation["rgb"].copy()
            obs_names = observation["joint_names"].tolist()
            obs_q = observation["joint_positions_rad"][0].tolist()
            obs_qd = observation["joint_velocities_rad_s"][0].tolist()
            obs_time = float(observation["time_s"][0])
        obs_dir = Path(request["observation_npz"]).parent
        require(sensor_rgb.shape == (480, 640, 3) and sensor_rgb.dtype == np.uint8, label + " invalid RGB sensor")
        png = Path(response["image_png"])
        require(sha(png) == response["image_sha256"], label + " request image hash mismatch")
        require(sha(obs_dir / "robot_camera.png") == call["observation_image_sha256"], label + " observation hash mismatch")
        user_contents = [part for item in body["input"] if item["role"] == "user" for part in item["content"]]
        images = [part["image_url"] for part in user_contents if part["type"] == "input_image"]
        publics = [json.loads(part["text"]) for part in user_contents if part["type"] == "input_text"]
        require(len(images) == len(publics) == 1, label + " invalid public request")
        require(images[0].startswith("data:image/png;base64,"), label + " external or invalid input image")
        submitted = rgb(io.BytesIO(base64.b64decode(images[0].split(",", 1)[1], validate=True)))
        for image in (rgb(png), rgb(obs_dir / "robot_camera.png"), submitted):
            require(np.array_equal(sensor_rgb, image), label + " submitted pixels differ from real robot camera")
        public = publics[0]
        require(public["robot"] == {"joint_names": obs_names, "joint_positions_rad": obs_q,
                                   "joint_velocities_rad_s": obs_qd}, label + " submitted proprioception mismatch")
        require(public["personalized_instruction"] == report["instruction"], label + " instruction mismatch")
        require(public["controlled_joint_names"] == controlled, label + " controlled joint mismatch")
        require(public["time_s"] == obs_time == call["simulation_time_s"] == trace["time_s"], label + " sensor time mismatch")
        require(public["previous_actions"] == [item["model_action"] for item in traces[max(0, index - 3):index]], label + " history mismatch")
        allowed_fields = {"personalized_instruction", "time_s", "decision_horizon_s", "robot", "controlled_joint_names",
                          "joint_limits_rad", "camera", "previous_actions"}
        require(set(public) == allowed_fields, label + " unexpected model input field")
        capture = read(request["metadata_json"])["capture"]
        fresh(capture, round(obs_time * 300), obs_time)
        latencies.append(response["inference_latency_s"])
        response_ids.append(raw["id"])
        require(response["usage"] == raw.get("usage", {}), label + " token usage mismatch")
        for key, value in response["usage"].items():
            if isinstance(value, int):
                usage_totals[key] = usage_totals.get(key, 0) + value
        call_evidence.append({"index": index, "model": raw["model"], "response_id": raw["id"],
                              "simulation_time_s": obs_time, "inference_latency_s": response["inference_latency_s"],
                              "usage": response["usage"], "input_image_sha256": sha(png),
                              "request_sha256": sha(response["request_json"]), "raw_response_sha256": sha(response["raw_response_json"]),
                              "api_attempts": response["api_attempts"], "intent": action["intent"],
                              "third_person_camera_side": camera_side,
                              "third_person_camera_eye": call["third_person_camera_eye"]})
    require(clipped_count == report["joint_limit_clipped_target_values"], "Joint clipping summary mismatch")

    # Reconstruct all 899 intervals after the first recorded target using the
    # raw model decisions, bounded setpoints and ten 300 Hz updates per frame.
    # The initial reset target predates the stored trajectory; it is not inferred
    # from measured positions, which already include six settling physics steps.
    predicted = targets[0].copy()
    max_reconstruction_error = 0.
    for frame in range(1, 900):
        for tick in range(frame * 10, (frame + 1) * 10):
            active = max(i for i, trace in enumerate(traces) if trace["time_s"] <= tick / 300 + 1e-9)
            bounded = np.asarray(traces[active]["bounded_joint_targets_rad"], dtype=predicted.dtype)
            delta = bounded - predicted
            predicted[controlled_indices] += np.clip(delta[controlled_indices], -slew / 300, slew / 300)
        difference = float(np.max(np.abs(predicted - targets[frame])))
        max_reconstruction_error = max(max_reconstruction_error, difference)
        require(difference < 2e-6, f"Frame {frame} targets do not match the model-driven controller")

    camera_rows = rows(out / "frame_camera_timing.jsonl")
    require(len(camera_rows) == 900, "Missing frame camera timing records")
    last_compute = -1
    global_step_offset = None
    for index, row in enumerate(camera_rows):
        require(row["frame"] == index, "Camera frame numbering mismatch")
        timestamp, step = (index + 1) / 30, (index + 1) * 10
        third, live = row["third_person"], row["live_robot_camera"]
        fresh(third, step, timestamp)
        fresh(live, step, timestamp)
        require(third["simulation_time_s"] == live["simulation_time_s"], "Camera views are not synchronized")
        require(third["simulation_physics_step"] == live["simulation_physics_step"], "Camera views have different physics states")
        if global_step_offset is None:
            global_step_offset = third["simulation_physics_step"] - step
        require(third["simulation_physics_step"] == global_step_offset + step, "Unexpected extra simulation physics")
        require(third["dispatcher_compute_before"] >= last_compute, "Render counters went backwards")
        require(live["dispatcher_compute_before"] >= third["dispatcher_compute_after"], "Live camera counter preceded third person")
        last_compute = live["dispatcher_compute_after"]
        active = max(i for i, trace in enumerate(traces) if trace["time_s"] < timestamp - 1e-9)
        require(row["inference_index"] == active and row["model_input_time_s"] == traces[active]["time_s"], "Displayed model input is not the latest consumed frame")
        require(row["third_person_camera_side"] == calls[active]["third_person_camera_side"], "Displayed third-person side differs from recorded camera choice")

    decoded = out / "decoded_frames"
    decoded.mkdir(exist_ok=True)
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-threads", "2", "-i", str(video),
        "-vf", "select=not(mod(n\\,90))", "-fps_mode", "vfr", "-frames:v", "10", "-q:v", "2", "-threads", "2", "-y",
        str(decoded / "frame_%02d.jpg")], check=True, timeout=180)
    frame_paths = sorted(decoded.glob("frame_*.jpg"))
    require(len(frame_paths) == 10, "Did not extract ten actual encoded-video frames")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    sheet = Image.new("RGB", (2400, 620), (13, 18, 26))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(frame_paths):
        frame = Image.open(path).convert("RGB")
        require(frame.size == (1920, 1080), "Decoded frame resolution mismatch")
        tile = frame.resize((480, 270), Image.Resampling.LANCZOS)
        x, y = (index % 5) * 480, (index // 5) * 310
        sheet.paste(tile, (x, y))
        draw.text((x + 12, y + 279), f"Video {index * 3:02d}s", font=font, fill=(240, 245, 250))
    sheet.save(out / "contact_sheet.jpg", quality=93)
    # Use the sample with the largest measured upper-body displacement so the
    # preview demonstrates actual motion; the video itself is never altered.
    preview_index = max(range(10), key=lambda i: float(np.linalg.norm(actual[i * 90, controlled_indices] - np.asarray(report["initial_joint_positions_rad"])[controlled_indices])))
    preview_source = frame_paths[preview_index]
    result = {
        "schema_version": "1.0", "status": "ok", "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation": "Independent CPU validation of raw Responses artifacts, physical trajectory, camera capture metadata and every encoded video frame",
        "validator": {"path": "scripts/validate_astra_video.py", "sha256": sha(__file__),
                      "pyav_version": av.__version__, "numpy_version": np.__version__,
                      "pillow_version": Image.__version__},
        "video": {**metadata, "sha256": sha(video), "size_bytes": video.stat().st_size, "ffmpeg_decoded_frames": int(progress["frame"]),
                  "ffmpeg_decode_errors": 0},
        "inference": {"model": "gpt-6-astra", "calls": len(calls), "response_ids": response_ids,
                      "latency_s": {"min": min(latencies), "median": statistics.median(latencies), "mean": statistics.mean(latencies),
                                    "max": max(latencies), "total": sum(latencies)}, "usage_totals": usage_totals,
                      "all_input_pixels_match_saved_sensors": True, "all_input_proprioception_matches_saved_sensors": True,
                      "all_actions_match_raw_provider_output": True, "call_evidence": call_evidence},
        "robot_motion": {"measured_shape": list(actual.shape), "commanded_shape": list(targets.shape), "finite": True,
                         "controlled_joints": len(controlled), "constant_leg_target_count": len(leg_indices),
                         "joint_limits_respected": True, "position_target_slew_limit_rad_s": slew,
                         "measured_target_slew_rad_s": observed_slew,
                         "target_reconstruction_max_error_rad": max_reconstruction_error,
                         "target_reconstruction_scope": "Frames 1..899 from frame 0 commanded target, model decisions and 300 Hz slew; initial reset target is not stored",
                         "joint_limit_clipped_target_values": clipped_count,
                         "measured_excursion_rad": {name: float(excursions[i]) for i, name in enumerate(names)}},
        "camera": {"synchronized_video_frames": len(camera_rows), "verified_fresh_captures": 1800 + len(calls),
                   "capture_added_physics_steps": 0, "live_view_timestamps_match": True, "latest_submitted_input_timestamps_match": True,
                   "robot_input_resolution": [640, 480], "third_person_source_resolution": [1440, 810],
                   "third_person_camera_mode": report["third_person_camera_mode"],
                   "third_person_camera_side_per_inference": [call["third_person_camera_side"] for call in calls]},
        "source_sha256": report["source_sha256"], "source_files_unchanged": True, "scene_sha256": report["scene_sha256"],
        "wall_elapsed_s": report["wall_elapsed_s"], "task_success_evaluated": False, "fixed_base": True,
        "preview_video_time_s": preview_index * 3,
    }
    if args.publish:
        destination = ROOT / "docs/assets/astra"
        destination.mkdir(parents=True, exist_ok=True)
        assets = {video: destination / "task1_gpt6_astra_30s.mp4", preview_source: destination / "task1_preview.jpg",
                  out / "contact_sheet.jpg": destination / "task1_contact_sheet.jpg"}
        for source, target in assets.items():
            shutil.copy2(source, target)
            require(sha(source) == sha(target), "Published asset mismatch")
        result["published_assets"] = {str(target.relative_to(ROOT)): sha(target) for target in assets.values()}
    (out / "video_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": "ok", "video": result["video"], "inference_count": len(calls),
                      "latency_s": result["inference"]["latency_s"], "usage_totals": usage_totals,
                      "measured_target_slew_rad_s": observed_slew, "target_reconstruction_max_error_rad": max_reconstruction_error,
                      "max_measured_joint_excursion_rad": float(excursions[controlled_indices].max()),
                      "wall_elapsed_s": report["wall_elapsed_s"], "preview_video_time_s": preview_index * 3,
                      "published_assets": result.get("published_assets", {})}, indent=2))


if __name__ == "__main__":
    main()
