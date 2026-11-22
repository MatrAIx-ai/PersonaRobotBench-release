#!/usr/bin/env python3
"""Render 90 real Isaac frames along an authored tour of the official NuRec room.

The endpoints are source-authored cameras. Linear translation and quaternion
SLERP between them are our visualization path, not a recorded camera trajectory.
This loads an existing NVIDIA reconstruction; it performs no reconstruction,
human replay, contact evaluation, or task-success evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np

from reference_scene_environment import SOURCE_RELATIVE_PATH, SOURCE_RP_PATH, SOURCE_VOLUME_PATH


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SMOKE = ROOT / "outputs/reviews/nurec_scene_20261004/official_smoke.json"
FRAME_COUNT, FPS = 90, 30
WIDTH, HEIGHT = 960, 540


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def interpolate_camera_poses(first, last, count=FRAME_COUNT):
    """Return endpoint-inclusive linear-position / shortest-arc SLERP poses."""
    first, last = np.asarray(first, float), np.asarray(last, float)
    if (first.shape != (7,) or last.shape != (7,)
            or not np.isfinite([first, last]).all() or not isinstance(count, int) or count < 2):
        raise ValueError("Require two finite xyz+xyzw poses and at least two frames")
    q0, q1 = first[3:].copy(), last[3:].copy()
    if not np.allclose([np.linalg.norm(q0), np.linalg.norm(q1)], 1.0, atol=1e-5):
        raise ValueError("Source quaternions must be normalized")
    q0 /= np.linalg.norm(q0)
    q1 /= np.linalg.norm(q1)
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    dot = float(np.clip(dot, -1, 1))
    alpha = np.linspace(0.0, 1.0, count)
    positions = (1 - alpha[:, None]) * first[:3] + alpha[:, None] * last[:3]
    if dot > 0.9995:
        rotations = (1 - alpha[:, None]) * q0 + alpha[:, None] * q1
    else:
        theta = np.arccos(dot)
        rotations = (np.sin((1 - alpha)[:, None] * theta) * q0
                     + np.sin(alpha[:, None] * theta) * q1) / np.sin(theta)
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    return np.concatenate((positions, rotations), axis=1)


def verify_source_files(entries):
    if len(entries) != 3:
        raise ValueError("Expected the three verified official office source files")
    checked = []
    for entry in entries:
        path = Path(entry["path"])
        actual = {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha(path)}
        if actual["sha256"] != entry["sha256"] or actual["bytes"] != entry["bytes"]:
            raise ValueError(f"Official source changed since verified smoke: {path.name}")
        checked.append(actual)
    return checked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing outputs are never overwritten")
    args = parser.parse_args(argv)
    for binary in ("ffmpeg", "ffprobe"):
        if not shutil.which(binary):
            parser.error(f"{binary} is required")
    smoke = json.loads(SOURCE_SMOKE.read_text())
    if smoke["status"] != "PASS" or not smoke.get("source_files_unchanged_after_run"):
        raise ValueError("The verified official room smoke report must be PASS")
    source_files = verify_source_files(smoke["source_files"])
    endpoints = smoke["poses"]
    if [x["source_camera"] for x in endpoints] != ["/World/Camera", "/OmniverseKit_Persp"]:
        raise ValueError("Expected the two verified source-authored perspective cameras")
    poses = interpolate_camera_poses(*(x["world_pose_xyzw"] for x in endpoints))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "room_tour_evidence.json"
    pose_path = output / "camera_poses.json"
    pose_path.write_text(json.dumps({
        "kind": "authored_visualization_path",
        "position_interpolation": "linear", "rotation_interpolation": "shortest-arc quaternion SLERP",
        "captured_camera_trajectory": False, "source_endpoints": endpoints,
        "fps": FPS, "frame_count": FRAME_COUNT, "encoded_duration_seconds": FRAME_COUNT / FPS,
        "poses": [{"frame": i, "video_time_seconds": i / FPS, "interpolation_alpha": i / (FRAME_COUNT - 1),
                   "world_pose_xyzw": p.tolist()} for i, p in enumerate(poses)],
    }, indent=2) + "\n")
    report = {
        "status": "RUNNING", "engine": "Isaac Sim 6", "scope": "official reference room camera tour",
        "source_repo": smoke["source_repo"], "source_revision": smoke["source_revision"],
        "source_license": smoke["source_license"], "source_credit": smoke["source_credit"],
        "source_files": source_files, "source_smoke": str(SOURCE_SMOKE), "source_smoke_sha256": sha(SOURCE_SMOKE),
        "renderer_script": str(Path(__file__).resolve()), "renderer_script_sha256": sha(__file__),
        "source_endpoint_poses": endpoints, "camera_poses": str(pose_path), "camera_poses_sha256": sha(pose_path),
        "camera_path_is_authored": True, "captured_camera_trajectory": False,
        "source_environment_reconstructed_in_this_run": False, "persona_dataset_scene": False,
        "actors_added": False, "physics_interaction_evaluated": False,
        "primary_metric": {"name": "personalized_goal_state_task_success", "status": "NOT_EVALUATED", "value": None},
        "resolution": [WIDTH, HEIGHT], "fps": FPS, "expected_frames": FRAME_COUNT, "frames_written": 0,
        "render_warmup_steps": 40, "retained_rgb": "last of two actual Isaac renders per authored pose",
        "frames": [], "source_files_unchanged_after_run": False,
        "limitations": [
            "This is an independently captured NVIDIA office, not an environment recovered from a persona dataset.",
            "The interpolated camera trajectory is authored for viewing; intermediate views need visual inspection.",
            "The source room is a neural rendering volume; its furniture is not reconstructed collision geometry.",
            "The inherited ground-plane proxy is not evidence of physical interaction or task success.",
            "Rendered motion comes from changing camera pose, with no human actor or policy in this tour.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    started = time.monotonic()
    app = cap = encoder = None
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True, "width": WIDTH, "height": HEIGHT,
            "renderer": "RealTimePathTracing", "multi_gpu": False,
            "extra_args": ["--enable", "omni.rtx.spg", "--enable", "isaacsim.replicator.nurec_utils",
                           "--/renderer/multiGpu/enabled=false"]})
        from PIL import Image
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        from isaacsim.replicator.nurec_utils.usd_utils import open_stage
        from isaacsim.replicator.nurec_utils.rendering_setup import setup_for_rendering, classify_stage
        from isaacsim.replicator.nurec_utils.render import RenderTargetFactory, CameraRenderer

        stage = open_stage(str((ROOT / SOURCE_RELATIVE_PATH).resolve()))
        if stage is None:
            raise RuntimeError("Cannot open verified official office stage")
        ok, _, has_spg, problems = setup_for_rendering(stage)
        report["setup_problems"] = problems
        if not ok:
            raise RuntimeError(str(problems))
        kinds = classify_stage(stage)
        report["stage_kinds"] = kinds._asdict()
        if not (kinds.volume or kinds.particle_field) or has_spg:
            raise RuntimeError("Expected the verified ordinary NuRec volume, without SPG exposure changes")
        report["collision_prims"] = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
        # Verify endpoint identity against the still-unmodified stage before any
        # camera override, not merely against a stored report.
        for endpoint in endpoints:
            mat = UsdGeom.Xformable(stage.GetPrimAtPath(endpoint["source_camera"])).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            q = mat.ExtractRotationQuat()
            actual = np.asarray([*mat.ExtractTranslation(), *q.GetImaginary(), q.GetReal()])
            expected = np.asarray(endpoint["world_pose_xyzw"])
            if (not np.allclose(actual[:3], expected[:3], atol=1e-8)
                    or not np.isclose(abs(actual[3:] @ expected[3:]), 1, atol=1e-8)):
                raise RuntimeError("Source camera endpoint differs from verified smoke")
        camera = UsdGeom.Camera(stage.GetPrimAtPath("/World/Camera"))
        intrinsics = {
            "projection": str(camera.GetProjectionAttr().Get()),
            "focal_length": float(camera.GetFocalLengthAttr().Get()),
            "horizontal_aperture": float(camera.GetHorizontalApertureAttr().Get()),
            "vertical_aperture": float(camera.GetVerticalApertureAttr().Get()),
            "horizontal_aperture_offset": float(camera.GetHorizontalApertureOffsetAttr().Get()),
            "vertical_aperture_offset": float(camera.GetVerticalApertureOffsetAttr().Get()),
            "clipping_range": list(camera.GetClippingRangeAttr().Get()),
            "f_stop": float(camera.GetFStopAttr().Get()),
            "focus_distance": float(camera.GetFocusDistanceAttr().Get()),
        }
        report["camera_intrinsics"] = intrinsics
        report["camera_intrinsics_note"] = "Unmodified /World/Camera lens intrinsics and clipping; authored RenderProduct resized to 960x540. Temporal shutter is set to zero and DLSS display-frame generation disabled for discrete camera-pose renders."
        stage.SetEditTarget(stage.GetSessionLayer())
        stage.SetTimeCodesPerSecond(FPS)
        stage.SetFramesPerSecond(FPS)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(FRAME_COUNT - 1)
        stage.GetPrimAtPath(SOURCE_RP_PATH).GetAttribute("resolution").Set(Gf.Vec2i(WIDTH, HEIGHT))
        stage.GetPrimAtPath(SOURCE_RP_PATH).GetAttribute("omni:rtx:dlss:frameGeneration").Set(False)
        camera.CreateShutterOpenAttr(0.0)
        camera.CreateShutterCloseAttr(0.0)
        report["render_frame_policy"] = {"dlss_frame_generation": False, "camera_shutter": [0.0, 0.0]}
        target = RenderTargetFactory(True).create(stage, "reference_room_tour", rp_path=SOURCE_RP_PATH)
        cap = CameraRenderer.open(stage, "reference_room_tour", app, target,
                                  warmup_steps=40, force_identity_exposure=False)

        def render(pose, frame, reads=2):
            for _ in range(reads):
                rgb = cap.render_at_pose(pose.tolist(), time_code=float(frame))
            if (rgb is None or rgb.shape != (HEIGHT, WIDTH, 3)
                    or not np.isfinite(rgb).all() or rgb.dtype != np.uint8):
                raise RuntimeError(f"Invalid RGB readback at tour frame {frame}")
            if rgb.std() < 3:
                raise RuntimeError(f"Flat image at tour frame {frame}")
            return np.ascontiguousarray(rgb)

        # Warmup reads are discarded and are not counted as tour frames.
        render(poses[0], 0, reads=4)
        video = output / "room_tour.mp4"
        encoder = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)
        first = previous = last = None
        changes = []
        with (output / "frame_evidence.jsonl").open("w") as evidence:
            for frame, pose in enumerate(poses):
                rgb = render(pose, frame)
                if previous is not None:
                    changes.append(float(np.abs(rgb.astype(float) - previous).mean()))
                previous, last = rgb.astype(float), rgb.copy()
                if first is None:
                    first = rgb.copy()
                statistics = {"frame": frame, "video_time_seconds": frame / FPS,
                    "world_pose_xyzw": pose.tolist(), "mean": float(rgb.mean()), "std": float(rgb.std()),
                    "raw_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}
                if frame in {0, FRAME_COUNT // 2, FRAME_COUNT - 1}:
                    image_path = output / f"frame_{frame:06d}.png"
                    Image.fromarray(rgb).save(image_path)
                    report["frames"].append({**statistics, "path": str(image_path), "sha256": sha(image_path)})
                encoder.stdin.write(rgb.tobytes())
                evidence.write(json.dumps(statistics) + "\n")
                report["frames_written"] += 1
                if report["frames_written"] % 15 == 0:
                    evidence.flush()
                    report_path.write_text(json.dumps(report, indent=2) + "\n")
                    print(f"TOUR_FRAME {report['frames_written']}/{FRAME_COUNT}", flush=True)
        encoder.stdin.close()
        if encoder.wait(timeout=45):
            raise RuntimeError("Video encoder failed")
        encoder = None
        report["adjacent_frame_mean_abs_rgb"] = {"min": min(changes), "median": float(np.median(changes)), "max": max(changes)}
        report["first_last_mean_abs_rgb"] = float(np.abs(first.astype(float) - last).mean())
        if max(changes) < 0.005 or report["first_last_mean_abs_rgb"] < 5:
            raise RuntimeError("Camera motion did not produce sufficient visible image change")
        # Contemporary negative control proves the inherited neural volume
        # contributes to this render. It is excluded from the 90-frame video.
        volume = UsdGeom.Imageable(stage.GetPrimAtPath(SOURCE_VOLUME_PATH))
        volume.MakeInvisible()
        for _ in range(4):
            control = cap.render_at_pose(poses[-1].tolist(), time_code=float(FRAME_COUNT - 1))
        if control is None or control.shape != last.shape or not np.isfinite(control).all():
            raise RuntimeError("Invalid volume-hidden control readback")
        Image.fromarray(control).save(output / "control_without_room.png")
        report["volume_hidden_mean_abs_rgb"] = float(np.abs(last.astype(float) - control).mean())
        volume.MakeVisible()
        if report["volume_hidden_mean_abs_rgb"] < 5:
            raise RuntimeError("No sufficient contribution from the NuRec room volume")
        probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration", "-of", "json", str(video)], text=True))
        stream = probe["streams"][0]
        if (int(stream["nb_read_frames"]) != FRAME_COUNT or stream["r_frame_rate"] != "30/1"
                or [stream["width"], stream["height"]] != [WIDTH, HEIGHT]):
            raise RuntimeError("Encoded video does not match the 90-frame/30fps/960x540 contract")
        verify_source_files(source_files)
        report.update(status="PASS_PENDING_VISUAL_INSPECTION", video=str(video), video_sha256=sha(video),
            video_probe=probe, source_files_unchanged_after_run=True,
            full_tour_rendered=True, visual_inspection={"completed": False},
            frame_evidence_sha256=sha(output / "frame_evidence.jsonl"))
    except Exception as exc:
        report.update(status="FAIL", error=str(exc), traceback=traceback.format_exc())
    finally:
        report["wall_seconds_before_shutdown"] = time.monotonic() - started
        # Persist before Kit teardown as some application configurations exit
        # the process from close(); update with cleanup details when it returns.
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        if encoder is not None:
            try:
                if encoder.stdin and not encoder.stdin.closed:
                    encoder.stdin.close()
                encoder.terminate()
                encoder.wait(timeout=10)
            except Exception as exc:
                report["encoder_cleanup_error"] = str(exc)
        for name, resource in (("renderer", cap), ("application", app)):
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    report[f"{name}_cleanup_error"] = str(exc)
        report["wall_seconds_including_shutdown"] = time.monotonic() - started
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print("PRB_ROOM_TOUR_RESULT " + json.dumps({key: report.get(key) for key in
              ("status", "frames_written", "video", "error", "wall_seconds_before_shutdown")}), flush=True)
    return 1 if report["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
