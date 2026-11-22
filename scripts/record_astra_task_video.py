#!/usr/bin/env python3
"""Run GPT-6 Astra visual feedback on Task 1 and record three synchronized views.

The remote model receives head-camera RGB, measured joints, limits and the
personalized instruction. Its absolute joint targets drive fixed-base G1 PhysX
at 300 Hz. The 30 fps composite includes third-person video, live robot RGB and
the exact latest image submitted for inference. Inference waits pause physics.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.probe_task_inference import (
    CameraCapture, as_array, atomic_json, configure_camera, gpu_snapshot, robot_sample,
)
from scripts.probe_gr00t_inference import G1_STATE_JOINTS, file_sha256
from scripts.record_gr00t_task_video import model_environment, stop_worker

JOINT_GROUPS = ("left_arm", "right_arm", "left_hand", "right_hand", "waist")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new recording directory")
    parser.add_argument("--duration", type=float, default=30.)
    parser.add_argument("--persona", default="A")
    parser.add_argument("--decision-interval", type=float, default=2., help="Seconds of simulation per model call")
    parser.add_argument("--worker-python", type=Path, default=ROOT / ".runtime/astra-client/bin/python")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--response-timeout", type=float, default=240.)
    parser.add_argument("--max-joint-speed", type=float, default=.8, help="Position-target slew limit, rad/s")
    parser.add_argument("--third-person-side", choices=("auto", "left", "right"), default="auto",
                        help="Auto cuts to the side of the arm with the largest requested movement")
    parser.add_argument("--without-background", action="store_true")
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    for field, low, high in (("duration", 0., 60.), ("decision_interval", .1, 10.),
                             ("max_joint_speed", 0., 2.), ("response_timeout", 0., 900.)):
        value = getattr(args, field)
        if not math.isfinite(value) or not low < value <= high:
            parser.error(f"{field} must be finite and in ({low}, {high}]")
    if round(args.duration * 30) < 1:
        parser.error("Duration must produce at least one frame at 30 fps")
    if args.ffmpeg is None:
        args.ffmpeg = Path(json.loads((ROOT / ".runtime/video_tools.json").read_text())["ffmpeg"])
    for path in (args.ffmpeg, args.worker_python):
        if not path.exists():
            parser.error("Required prerequisite is missing: " + str(path))
    if not args.preview_only and not os.environ.get(args.api_key_env):
        parser.error("Set credential environment variable " + args.api_key_env)
    args.output = args.output.absolute()
    return args


def main():
    args = arguments()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    inputs, exchange, observations = [out / name for name in ("inputs", "exchange", "observations")]
    for directory in (inputs, exchange, observations):
        directory.mkdir()
    for command in (["export-case", "--task", "1", "--case", args.persona, "--output", str(inputs / "profile.json")],
                    ["compile", "--task", "1", "--profile", str(inputs / "profile.json"), "--output", str(inputs / "instruction.json")]):
        subprocess.run(["python3", "-m", "persona_bridge", *command], cwd=ROOT, check=True, env=model_environment())
    from persona_bridge.runtime import load_compiled_instruction
    from scripts.background_paths import scene_path

    task_root = ROOT / "tasks/shared_desk"
    config = json.loads((task_root / "config/task.json").read_text())
    compiled = load_compiled_instruction(inputs / "instruction.json", task_id=1, folder="shared_desk",
                                         persona=args.persona, config_instruction=config["instruction"])
    scene = scene_path(task_root, home=not args.without_background)
    physics_hz, fps, video_size, view_size, ego_size = 300, 30, (1920, 1080), (1440, 810), (640, 480)
    dt = 1 / physics_hz
    total_frames = round(args.duration * fps)
    steps_per_frame = physics_hz // fps
    total_steps = total_frames * steps_per_frame
    interval_steps = max(1, round(args.decision_interval * physics_hz))
    report = {
        "schema_version": "1.0", "status": "starting", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": 1, "persona": args.persona, "model": "gpt-6-astra", "transport": "Responses API",
        "scene": str(scene), "scene_sha256": file_sha256(scene),
        "scope": "GPT-6 Astra image/state feedback producing joint targets for fixed-base G1 PhysX; no task scoring",
        "furnished_background": not args.without_background, "actions_applied_to_robot": False,
        "task_success_evaluated": False, "full_whole_body_control": False,
        "executed_action_groups": list(JOINT_GROUPS), "instruction": compiled.instruction,
        "physics_hz": physics_hz, "decision_interval_s": interval_steps * dt,
        "position_target_slew_limit_rad_s": args.max_joint_speed,
        "third_person_camera_mode": args.third_person_side,
        "video": {"width": video_size[0], "height": video_size[1], "fps": fps, "planned_frames": total_frames,
                  "third_person_source_resolution": view_size, "robot_camera_source_resolution": ego_size,
                  "time_basis": "simulation time; inference waits omitted; fresh live views every frame",
                  "panels": ["third_person", "latest_actual_inference_input", "live_robot_camera"]},
        "source_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in (
            Path(__file__), ROOT / "scripts/astra_video_policy_worker.py", ROOT / "persona_bridge/astra.py",
            ROOT / "scripts/robot_video_composite.py", ROOT / "scripts/probe_task_inference.py",
            ROOT / "scripts/record_gr00t_task_video.py", ROOT / "scripts/probe_gr00t_inference.py") if p.exists()},
        "inference_calls": [], "gpu_snapshots": [],
    }
    report_path = out / "recording_report.json"
    app = camera = ego = worker = encoder = None
    worker_log = encoder_log = trace_log = camera_log = None
    exit_code, started = 1, time.monotonic()
    try:
        atomic_json(report_path, report)
        from isaacsim import SimulationApp
        # Recorder options have already been parsed. Keep them out of Kit's
        # separate command-line parser (which also recognizes --output, etc.).
        recorder_argv = sys.argv
        sys.argv = sys.argv[:1]
        app = SimulationApp({
            "headless": True, "hide_ui": True, "disable_viewport_updates": True,
            "width": view_size[0], "height": view_size[1], "window_width": view_size[0], "window_height": view_size[1],
            "active_gpu": 0, "physics_gpu": 0, "multi_gpu": False, "max_gpu_count": 1,
            "renderer": "RealTimePathTracing", "max_bounces": 3, "max_specular_transmission_bounces": 1,
            "max_volume_bounces": 0, "samples_per_pixel_per_frame": 1, "anti_aliasing": 4,
            "denoiser": False, "sync_loads": True,
        })
        sys.argv = recorder_argv
        import carb.settings
        import numpy as np
        import omni.timeline
        import omni.usd
        from PIL import Image
        from pxr import Gf, UsdGeom
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from scripts.robot_video_composite import RobotVideoCompositor

        timeline = omni.timeline.get_timeline_interface()
        timeline.pause()
        context = omni.usd.get_context()
        if not context.open_stage(str(scene)):
            raise RuntimeError("Failed to open task scene")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        for _ in range(4):
            app.update()
        sys.path.insert(0, str(task_root))
        task = importlib.import_module("isaac_task").SharedDeskTask(args.persona)
        SimulationManager.setup_simulation(dt=dt, device="cpu")
        timeline.play()
        app.update()
        SimulationManager.step()
        task.reset()
        names = list(task.robot.dof_names)
        if len(set(names)) != 43:
            raise RuntimeError("Expected 43 named G1 joints")
        executed_names = [name for group in JOINT_GROUPS for name in G1_STATE_JOINTS[group]]
        executed_indices = np.asarray([names.index(name) for name in executed_names])
        links_paths = list(task.robot.link_paths[0])
        links = RigidPrim(links_paths, reset_xform_op_properties=False)
        units = float(UsdGeom.GetStageMetersPerUnit(stage))
        anchor = stage.GetPrimAtPath("/World/Robot/TaskBaseAnchor")
        if not anchor or not anchor.IsActive():
            raise RuntimeError("This demonstration requires the authored fixed-base anchor")
        commanded = as_array(task.robot.get_dof_positions())[0].copy()
        lower, upper = [as_array(x)[0].copy() for x in task.robot.get_dof_limits()]
        if np.any(lower > upper):
            raise RuntimeError("Invalid live joint limits")
        joint_limits = {n: [float(lo), float(hi)] for n, lo, hi in zip(names, lower, upper)}
        task.apply_joint_targets(dict(zip(names, commanded.tolist())))
        for _ in range(6):
            SimulationManager.step(update_fabric=SimulationManager.is_fabric_enabled())
        initial_step = int(SimulationManager.get_num_physics_steps())
        sample = robot_sample(task.robot, links, units)
        initial_q = sample["joint_positions_rad"].copy()
        camera_info = configure_camera(stage, SimpleNamespace(camera=None, camera_view="head", width=ego_size[0], height=ego_size[1]),
                                       config, links_paths, sample, units)
        ego = CameraCapture(stage, camera_info["prim_path"], ego_size)
        view_path = "/World/Cameras/AstraActionVideo"
        view = UsdGeom.Camera.Define(stage, view_path)
        camera_side = "left" if args.third_person_side == "auto" else args.third_person_side
        eye, target = ((-1.65 if camera_side == "left" else 1.65), -2.1, 1.7), (0., -.12, .78)
        view_transform = view.AddTransformOp()
        view_transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        view.CreateFocalLengthAttr(26.)
        view.CreateHorizontalApertureAttr(30.)
        view.CreateVerticalApertureAttr(30. * view_size[1] / view_size[0])
        view.CreateClippingRangeAttr(Gf.Vec2f(.03, 100.))
        camera = CameraCapture(stage, view_path, view_size)
        settings = carb.settings.get_settings()
        app.reset_render_settings()
        settings.set("/rtx/rendermode", "RealTimePathTracing")
        settings.set_int("/rtx/post/aa/op", 4)
        settings.set_bool("/rtx-transient/dlssg/enabled", False)
        settings.set_bool("/rtx/hydra/supportMultiTickRate", True)
        compositor = RobotVideoCompositor(size=video_size, model_label="GPT-6 Astra", task_label=f"Task 1 / Persona {args.persona}")
        for _ in range(5):
            preview, _ = camera.capture(SimulationManager, 0, dt)
        initial_head, _ = ego.capture(SimulationManager, 0, dt)
        if preview.std() < 5 or initial_head.std() < 5:
            raise RuntimeError("Camera render appears blank")
        initial_composite = compositor.compose(third_person=Image.fromarray(preview), inference_input=Image.fromarray(initial_head),
            simulation_time_s=0., inference_count=0, command="Preparing first visual inference", input_time_s=0.,
            live_robot_view=Image.fromarray(initial_head), live_time_s=0.)
        initial_composite.save(out / "initial.png")
        Image.fromarray(initial_head).save(out / "initial_robot_camera.png")
        report.update(camera={"eye": eye, "target": target, "focal_length": 26., "head_input": camera_info},
                      joint_names=names, executed_joint_names=executed_names, joint_limits_rad=joint_limits,
                      initial_joint_positions_rad=initial_q.tolist())
        report["gpu_snapshots"].append(gpu_snapshot("scene_and_two_cameras", 0))
        print(json.dumps({"event": "preview_ready", "image": str(out / "initial.png")}), flush=True)
        if args.preview_only:
            report["status"], exit_code = "preview_only", 0
            return 0

        from persona_bridge.astra import validate_action
        worker_log = (out / "astra.log").open("w")
        worker = subprocess.Popen([str(args.worker_python.absolute()), str(ROOT / "scripts/astra_video_policy_worker.py"),
            "--exchange-dir", str(exchange), "--base-url", args.base_url, "--api-key-env", args.api_key_env,
            "--timeout", str(args.response_timeout), "--api-timeout", str(args.response_timeout), "--max-retries", "0"],
            cwd=ROOT, stdout=worker_log, stderr=subprocess.STDOUT,
            start_new_session=True, env=model_environment())
        encoder_log = (out / "ffmpeg.log").open("w")
        video_path = out / f"task1_gpt6_astra_{args.duration:g}s.mp4"
        encoder = subprocess.Popen([str(args.ffmpeg), "-hide_banner", "-loglevel", "warning", "-y", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{video_size[0]}x{video_size[1]}", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2", str(video_path)],
            stdin=subprocess.PIPE, stderr=encoder_log)
        trace_log = (out / "action_execution.jsonl").open("w")
        camera_log = (out / "frame_camera_timing.jsonl").open("w")
        episode_step = frame_count = call_index = clipping_count = slew_count = 0
        all_q, all_targets, frame_times = [], [], []
        max_frame_change = 0.
        policy_done = False
        intent = ""
        bounded = commanded.copy()
        while episode_step < total_steps:
            input_time = episode_step * dt
            head_pixels, capture_info = ego.capture(SimulationManager, episode_step, dt)
            sample = robot_sample(task.robot, links, units)
            obs_dir = observations / f"{call_index:03d}"
            obs_dir.mkdir()
            obs_path, metadata_path = obs_dir / "observation.npz", obs_dir / "metadata.json"
            np.savez_compressed(obs_path, rgb=head_pixels, joint_names=np.asarray(names),
                joint_positions_rad=sample["joint_positions_rad"][None], joint_velocities_rad_s=sample["joint_velocities_rad_s"][None],
                time_s=np.asarray([input_time]))
            Image.fromarray(head_pixels).save(obs_dir / "robot_camera.png")
            atomic_json(metadata_path, {"camera_view": "head_approximate", "camera_path": camera_info["prim_path"],
                "capture": capture_info, "joint_limits_rad": joint_limits, "controlled_joint_names": executed_names})
            request_id = uuid.uuid4().hex
            response_path = exchange / f"response_{call_index:03d}.json"
            horizon = min(interval_steps, total_steps - episode_step)
            atomic_json(exchange / f"request_{call_index:03d}.json", {"schema_version": "1.0", "status": "ready",
                "request_id": request_id, "observation_npz": str(obs_path), "metadata_json": str(metadata_path),
                "instruction": compiled.instruction, "response_path": str(response_path), "decision_horizon_s": horizon * dt})
            wait_start = time.monotonic()
            while not response_path.exists():
                if worker.poll() is not None:
                    raise RuntimeError("Astra worker exited; see astra.log and exchange/worker_error.json")
                if time.monotonic() - wait_start > args.response_timeout + 10:
                    raise TimeoutError("Astra inference response timed out")
                time.sleep(.1)
            response = json.loads(response_path.read_text())
            if response.get("request_id") != request_id or response.get("status") != "ok" or response.get("model") != "gpt-6-astra":
                raise RuntimeError("Astra inference failed; inspect response artifact " + str(response_path))
            if int(SimulationManager.get_num_physics_steps()) != initial_step + episode_step:
                raise RuntimeError("Physics advanced during inference wait")
            action = validate_action(response["action"], executed_names)
            desired = bounded.copy()
            for item in action["joint_targets_rad"]:
                desired[names.index(item["joint"])] = item["position_rad"]
            bounded = np.clip(desired, lower, upper)
            clipping_count += int(np.count_nonzero(desired != bounded))
            if args.third_person_side == "auto":
                # The recording camera follows the model's most active arm.
                # This only changes the observer view, never model input or
                # robot targets. Keep the current side for small/tied motions.
                activity = {side: sum(abs(float(bounded[names.index(n)] - sample["joint_positions_rad"][names.index(n)]))
                                     for n in G1_STATE_JOINTS[side + "_arm"]) for side in ("left", "right")}
                selected = "left" if activity["left"] > activity["right"] else "right"
                if abs(activity["left"] - activity["right"]) > .05 and selected != camera_side:
                    camera_side = selected
                    eye = ((-1.65 if camera_side == "left" else 1.65), -2.1, 1.7)
                    view_transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
                    for _ in range(3):
                        camera.capture(SimulationManager, episode_step, dt)
            intent, policy_done = action["intent"], action["done"]
            # A completion claim holds the last model target for the remaining
            # video budget. It does not imply benchmark success.
            if policy_done:
                horizon = total_steps - episode_step
            call_record = {"index": call_index, "request_id": request_id, "response_id": response["response_id"],
                "model": response["model"], "simulation_time_s": input_time, "response": str(response_path),
                "inference_latency_s": response["inference_latency_s"], "executed_physics_steps": horizon,
                "observation_image_sha256": file_sha256(obs_dir / "robot_camera.png"), "intent": intent, "done": policy_done,
                "third_person_camera_side": camera_side, "third_person_camera_eye": list(eye)}
            report["inference_calls"].append(call_record)
            trace_log.write(json.dumps({"time_s": input_time, "call": call_index, "model_action": action,
                "raw_joint_targets_rad": desired.tolist(), "bounded_joint_targets_rad": bounded.tolist()}) + "\n")
            report["status"] = "recording"
            for _ in range(horizon):
                delta = bounded - commanded
                slew = args.max_joint_speed * dt
                slew_count += int(np.count_nonzero(np.abs(delta[executed_indices]) > slew))
                commanded[executed_indices] += np.clip(delta[executed_indices], -slew, slew)
                task.apply_joint_targets(dict(zip(names, commanded.tolist())))
                report["actions_applied_to_robot"] = True
                SimulationManager.step(update_fabric=SimulationManager.is_fabric_enabled())
                episode_step += 1
                if episode_step % steps_per_frame == 0:
                    frame, frame_capture = camera.capture(SimulationManager, episode_step, dt)
                    # Independently check each render product's freshness. Both
                    # captures leave physics unchanged at this exact timestamp.
                    live_head, live_capture = ego.capture(SimulationManager, episode_step, dt)
                    if live_head.shape != (ego_size[1], ego_size[0], 3) or live_head.dtype != np.uint8:
                        raise RuntimeError("Invalid live robot camera frame")
                    q = as_array(task.robot.get_dof_positions())[0].copy()
                    if not np.isfinite(q).all():
                        raise RuntimeError("Nonfinite actual robot state")
                    all_q.append(q)
                    all_targets.append(commanded.copy())
                    frame_times.append(episode_step * dt)
                    max_frame_change = max(max_frame_change, float(np.abs(frame.astype(np.int16) - preview.astype(np.int16)).mean()))
                    annotated = compositor.compose(third_person=Image.fromarray(frame), inference_input=Image.fromarray(head_pixels),
                        simulation_time_s=episode_step * dt, inference_count=call_index + 1, command=intent,
                        input_time_s=input_time, live_robot_view=Image.fromarray(live_head), live_time_s=episode_step * dt,
                        instruction=compiled.instruction,
                        status=f"Third-person: {camera_side} side | Fixed base | Simulation time; inference waits omitted")
                    camera_log.write(json.dumps({"frame": frame_count, "model_input_time_s": input_time,
                        "inference_index": call_index, "third_person_camera_side": camera_side,
                        "third_person": frame_capture, "live_robot_camera": live_capture}) + "\n")
                    encoder.stdin.write(annotated.tobytes())
                    if frame_count % (fps * 3) == 0:
                        annotated.save(out / f"frame_{frame_count:04d}.png")
                    frame_count += 1
                    if frame_count % fps == 0:
                        report["video"]["frames_written"] = frame_count
                        report["simulation_time_s"] = episode_step * dt
                        atomic_json(report_path, report)
                        print(json.dumps({"event": "recording_progress", "frames": frame_count,
                            "simulation_time_s": episode_step * dt}), flush=True)
            call_index += 1
            trace_log.flush()
            camera_log.flush()
            report["video"]["frames_written"] = frame_count
            report["simulation_time_s"] = episode_step * dt
            atomic_json(report_path, report)
            print(json.dumps({"event": "decision_executed", "call": call_index, "simulation_time_s": episode_step * dt,
                "inference_s": response["inference_latency_s"], "frames": frame_count, "intent": intent}), flush=True)
        atomic_json(exchange / "stop.json", {"status": "stop"})
        worker.wait(timeout=30)
        if worker.returncode:
            raise RuntimeError("Astra worker exited with error")
        encoder.stdin.close()
        if encoder.wait(timeout=60):
            raise RuntimeError("Video encoder failed; see ffmpeg.log")
        if frame_count != total_frames:
            raise RuntimeError("Video frame count mismatch")
        actual_q = np.stack(all_q)
        np.savez_compressed(out / "robot_motion.npz", joint_names=np.asarray(names), time_s=np.asarray(frame_times),
            joint_positions_rad=actual_q, commanded_joint_targets_rad=np.stack(all_targets))
        excursions = np.ptp(np.vstack([initial_q, actual_q]), axis=0)
        motion = {name: float(excursions[i]) for i, name in enumerate(names) if name in executed_names}
        if max(motion.values()) < .02 or max_frame_change < .1:
            raise RuntimeError("Recording contains no meaningful measured robot motion")
        annotated.save(out / "final.png")
        report.update(status="ok", measured_joint_excursion_rad=motion, max_rgb_change_from_initial=max_frame_change,
            joint_limit_clipped_target_values=clipping_count, rate_limited_joint_tick_values=slew_count,
            inference_call_count=call_index, model_reported_done=policy_done,
            execution_note="Model-selected absolute joint targets, live joint limits and target slew limit; PhysX integration. Legs held at reset targets; root anchor retained.")
        report["video"].update(path=str(video_path), duration_s=frame_count / fps, frame_count=frame_count, sha256=file_sha256(video_path))
        report["gpu_snapshots"].append(gpu_snapshot("recording_complete", 0))
        exit_code = 0
        return 0
    except BaseException as error:
        report.update(status="error", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        traceback.print_exc()
        return 1
    finally:
        atomic_json(exchange / "stop.json", {"status": "stop"})
        stop_worker(worker)
        if encoder is not None and encoder.poll() is None:
            try:
                encoder.stdin.close()
                encoder.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                encoder.kill()
                encoder.wait()
        for stream in (worker_log, encoder_log, trace_log, camera_log):
            if stream is not None:
                stream.close()
        report["wall_elapsed_s"] = time.monotonic() - started
        atomic_json(report_path, report)
        for product in (camera, ego):
            if product is not None:
                product.close()
        if app is not None:
            app.close(exit_code=exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
