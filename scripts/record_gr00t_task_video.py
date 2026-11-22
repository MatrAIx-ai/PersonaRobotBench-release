#!/usr/bin/env python3
"""Record real GR00T-controlled fixed-base G1 motion in the Task 1 simulator.

Run with Isaac Sim 6's Python launcher. The separate model worker consumes live
head-camera images and measured joints. Decoded arms, hands and waist positions
drive PhysX; no root animation or scripted joint trajectory is used. Locomotion
outputs are saved but not executed. Video time is simulation time, excluding
model inference waits. No task-success evaluation is performed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import signal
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

JOINT_GROUPS = ("left_arm", "right_arm", "left_hand", "right_hand", "waist")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new recording directory")
    parser.add_argument("--duration", type=float, default=30.)
    parser.add_argument("--persona", default="A")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30, choices=(30,))
    parser.add_argument("--without-background", action="store_true")
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--gr00t-python", type=Path, default=ROOT / ".venv-gr00t-compat/bin/python")
    parser.add_argument("--gr00t-code", type=Path, default=ROOT / ".runtime/Isaac-GR00T-N1.6.1")
    parser.add_argument("--model-path", type=Path, default=ROOT / ".runtime/models/GR00T-N1.6-G1-PnPAppleToPlate")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--response-timeout", type=float, default=600.)
    parser.add_argument("--max-joint-speed", type=float, default=2.0, help="Position-target slew limit, rad/s")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not 0 < args.duration <= 60:
        parser.error("Duration must be finite and in (0, 60]")
    if args.width < 320 or args.height < 240 or args.width % 2 or args.height % 2:
        parser.error("Video dimensions must be even and at least 320x240")
    if args.max_joint_speed <= 0 or not math.isfinite(args.max_joint_speed):
        parser.error("Max joint speed must be finite and positive")
    if args.ffmpeg is None:
        args.ffmpeg = Path(json.loads((ROOT / ".runtime/video_tools.json").read_text())["ffmpeg"])
    for path in (args.ffmpeg, args.gr00t_python, args.gr00t_code, args.model_path):
        if not path.exists():
            parser.error("Required prerequisite is missing: " + str(path))
    args.output = args.output.absolute()
    return args


def stop_worker(worker):
    if worker is not None and worker.poll() is None:
        os.killpg(worker.pid, signal.SIGTERM)
        try:
            worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=10)


def model_environment():
    """Keep Isaac's Python/CUDA library search paths out of other interpreters."""
    environment = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV"):
        environment.pop(name, None)
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def main():
    args = arguments()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    inputs, exchange, observations = [out / name for name in ("inputs", "exchange", "observations")]
    for directory in (inputs, exchange, observations):
        directory.mkdir()
    subprocess.run(["python3", "-m", "persona_bridge", "export-case", "--task", "1", "--case", args.persona,
                    "--output", str(inputs / "profile.json")], cwd=ROOT, check=True, env=model_environment())
    subprocess.run(["python3", "-m", "persona_bridge", "compile", "--task", "1", "--profile", str(inputs / "profile.json"),
                    "--output", str(inputs / "instruction.json")], cwd=ROOT, check=True, env=model_environment())
    from persona_bridge.runtime import load_compiled_instruction
    from scripts.background_paths import scene_path

    task_root = ROOT / "tasks/shared_desk"
    config = json.loads((task_root / "config/task.json").read_text())
    compiled = load_compiled_instruction(inputs / "instruction.json", task_id=1, folder="shared_desk",
                                         persona=args.persona, config_instruction=config["instruction"])
    scene = scene_path(task_root, home=not args.without_background)
    # 300 Hz divides both the checkpoint's native 50 Hz action rate and 30 fps
    # recording exactly, avoiding a silently slowed or jittered action sequence.
    physics_hz, action_hz = 300, 50
    dt = 1 / physics_hz
    total_frames = round(args.duration * args.fps)
    total_steps = total_frames * (physics_hz // args.fps)
    steps_per_action, steps_per_frame = physics_hz // action_hz, physics_hz // args.fps
    report = {
        "schema_version": "1.0", "status": "starting", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": 1, "persona": args.persona, "scene": str(scene), "scene_sha256": file_sha256(scene),
        "scope": "Actual GR00T sensor-feedback inference driving PhysX G1 joint targets in Isaac Sim; fixed base; no task scoring",
        "furnished_background": not args.without_background, "actions_applied_to_robot": False,
        "task_success_evaluated": False, "full_whole_body_control": False,
        "executed_action_groups": list(JOINT_GROUPS), "unexecuted_action_groups": ["base_height_command", "navigate_command"],
        "instruction": compiled.instruction, "physics_hz": physics_hz, "action_hz": action_hz,
        "action_hz_source": "https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/resolve/main/unitree_g1.LMPnPAppleToPlateDC/meta/info.json",
        "video": {"width": args.width, "height": args.height, "fps": args.fps, "planned_frames": total_frames,
                  "time_basis": "simulation time; inference waits omitted; no repeated or interpolated video frames"},
        "position_target_slew_limit_rad_s": args.max_joint_speed,
        "source_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in (
            Path(__file__), ROOT / "scripts/gr00t_video_policy_worker.py", ROOT / "scripts/gr00t_memory_probe.py")},
        "inference_calls": [], "gpu_snapshots": [],
    }
    report_path = out / "recording_report.json"
    app = camera = ego = worker = encoder = None
    worker_log = encoder_log = trace_log = None
    exit_code = 1
    started = time.monotonic()
    try:
        atomic_json(report_path, report)
        from isaacsim import SimulationApp
        app = SimulationApp({
            "headless": True, "hide_ui": True, "disable_viewport_updates": True,
            "width": args.width, "height": args.height, "window_width": args.width, "window_height": args.height,
            "active_gpu": 0, "physics_gpu": 0, "multi_gpu": False, "max_gpu_count": 1,
            "renderer": "RealTimePathTracing", "max_bounces": 3, "max_specular_transmission_bounces": 1,
            "max_volume_bounces": 0, "samples_per_pixel_per_frame": 1, "anti_aliasing": 4,
            "denoiser": False, "sync_loads": True,
        })
        import carb.settings
        import numpy as np
        import omni.timeline
        import omni.usd
        from PIL import Image, ImageDraw, ImageFont
        from pxr import Gf, UsdGeom
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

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
        link_paths = list(task.robot.link_paths[0])
        links = RigidPrim(link_paths, reset_xform_op_properties=False)
        units = float(UsdGeom.GetStageMetersPerUnit(stage))
        anchor = stage.GetPrimAtPath("/World/Robot/TaskBaseAnchor")
        if not anchor or not anchor.IsActive():
            raise RuntimeError("The demo requires the task's authored fixed-base anchor")
        initial_q = as_array(task.robot.get_dof_positions())[0].copy()
        lower, upper = [as_array(x)[0].copy() for x in task.robot.get_dof_limits()]
        if np.any(lower > upper):
            raise RuntimeError("Invalid live joint limits")
        commanded = initial_q.copy()
        task.apply_joint_targets(dict(zip(names, commanded.tolist())))
        # Only the documented task reset sets articulation positions. All motion
        # after this point comes from position targets and integrated PhysX steps.
        for _ in range(6):
            SimulationManager.step(update_fabric=SimulationManager.is_fabric_enabled())
        initial_step = int(SimulationManager.get_num_physics_steps())
        sample = robot_sample(task.robot, links, units)
        initial_q = sample["joint_positions_rad"].copy()
        camera_info = configure_camera(stage, SimpleNamespace(camera=None, camera_view="head", width=320, height=240),
                                       config, link_paths, sample, units)
        ego = CameraCapture(stage, camera_info["prim_path"], (320, 240))
        view_path = "/World/Cameras/Gr00tActionVideo"
        view = UsdGeom.Camera.Define(stage, view_path)
        eye, target = (1.4, -1.8, 1.5), (0., -.15, .70)
        view.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        view.CreateFocalLengthAttr(26.)
        view.CreateHorizontalApertureAttr(30.)
        view.CreateVerticalApertureAttr(30. * args.height / args.width)
        view.CreateClippingRangeAttr(Gf.Vec2f(.03, 100.))
        camera = CameraCapture(stage, view_path, (args.width, args.height))
        settings = carb.settings.get_settings()
        app.reset_render_settings()
        settings.set("/rtx/rendermode", "RealTimePathTracing")
        settings.set_int("/rtx/post/aa/op", 4)
        settings.set_bool("/rtx-transient/dlssg/enabled", False)
        settings.set_bool("/rtx/hydra/supportMultiTickRate", True)
        for _ in range(5):
            preview, _ = camera.capture(SimulationManager, 0, dt)
        if preview.std() < 5:
            raise RuntimeError("Third-person render appears blank")
        Image.fromarray(preview).save(out / "initial.png")
        report["camera"] = {"eye": eye, "target": target, "focal_length": 26., "head_input": camera_info}
        report["gpu_snapshots"].append(gpu_snapshot("scene_and_two_cameras", 0))
        print(json.dumps({"event": "preview_ready", "image": str(out / "initial.png")}), flush=True)
        if args.preview_only:
            report["status"] = "preview_only"
            exit_code = 0
            return 0

        worker_log = (out / "gr00t.log").open("w")
        worker_command = [os.path.abspath(args.gr00t_python), str(ROOT / "scripts/gr00t_video_policy_worker.py"),
                          "--exchange-dir", str(exchange), "--gr00t-code", str(args.gr00t_code.absolute()),
                          "--model-path", str(args.model_path.absolute()), "--timeout", str(args.response_timeout)]
        worker = subprocess.Popen(worker_command, cwd=ROOT, stdout=worker_log, stderr=subprocess.STDOUT,
                                  start_new_session=True, env=model_environment())
        report["worker_command"] = worker_command
        encoder_log = (out / "ffmpeg.log").open("w")
        video_path = out / f"task1_gr00t_{args.duration:g}s.mp4"
        encoder = subprocess.Popen([
            str(args.ffmpeg), "-hide_banner", "-loglevel", "warning", "-y", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{args.width}x{args.height}", "-framerate", str(args.fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2", str(video_path),
        ], stdin=subprocess.PIPE, stderr=encoder_log)
        trace_log = (out / "action_execution.jsonl").open("w")
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", max(14, args.width // 64))
        except OSError:
            font = ImageFont.load_default()

        executed_names = [name for group in JOINT_GROUPS for name in G1_STATE_JOINTS[group]]
        executed_indices = np.asarray([names.index(name) for name in executed_names])
        group_indices = {group: [names.index(name) for name in G1_STATE_JOINTS[group]] for group in JOINT_GROUPS}
        report["joint_names"] = names
        report["executed_joint_names"] = executed_names
        report["joint_limits_rad"] = {n: [float(lo), float(hi)] for n, lo, hi in zip(names, lower, upper)}
        report["initial_joint_positions_rad"] = initial_q.tolist()
        frame_count = episode_step = 0
        all_q, all_targets, frame_times = [], [], []
        clipping_count = slew_count = 0
        max_frame_change = 0.
        call_index = 0
        while episode_step < total_steps:
            # One render graph updates both products. The policy reads its own
            # head view, never the third-person recording view.
            head_pixels, capture_info = ego.capture(SimulationManager, episode_step, dt)
            if head_pixels.shape != (240, 320, 3) or head_pixels.dtype != np.uint8:
                raise RuntimeError("Invalid live head camera frame")
            sample = robot_sample(task.robot, links, units)
            obs_dir = observations / f"{call_index:03d}"
            obs_dir.mkdir()
            obs_path = obs_dir / "observation.npz"
            np.savez_compressed(obs_path, rgb=head_pixels, rgb_history=head_pixels[None],
                                joint_names=np.asarray(names), joint_positions_rad=sample["joint_positions_rad"][None],
                                joint_velocities_rad_s=sample["joint_velocities_rad_s"][None],
                                time_s=np.asarray([episode_step * dt]))
            metadata_path = obs_dir / "metadata.json"
            atomic_json(metadata_path, {"camera_view": "head_approximate", "camera_path": camera_info["prim_path"],
                                       "raw_instruction": compiled.raw_instruction, "compiled_instruction": compiled.payload,
                                       "capture": capture_info, "joint_names": names})
            request_id = uuid.uuid4().hex
            response_path = exchange / f"response_{call_index:03d}.json"
            request = {"schema_version": "1.0", "status": "ready", "request_id": request_id,
                       "observation_npz": str(obs_path), "metadata_json": str(metadata_path),
                       "instruction": compiled.instruction, "response_path": str(response_path),
                       "simulator_pid": os.getpid(), "simulator_loaded": True}
            atomic_json(exchange / f"request_{call_index:03d}.json", request)
            wait_start = time.monotonic()
            while not response_path.exists():
                if worker.poll() is not None:
                    raise RuntimeError("Model worker exited; see gr00t.log and exchange/worker_error.json")
                if time.monotonic() - wait_start > args.response_timeout:
                    raise TimeoutError("Inference response timed out")
                time.sleep(.1)
            response = json.loads(response_path.read_text())
            if response.get("request_id") != request_id or response.get("status") != "ok":
                raise RuntimeError("Inference failed: " + json.dumps(response))
            if int(SimulationManager.get_num_physics_steps()) != initial_step + episode_step:
                raise RuntimeError("Physics advanced during inference wait")
            with np.load(response["action_npz"], allow_pickle=False) as archive:
                actions = {key: archive[key].copy() for key in archive.files}
            call_record = {"index": call_index, "request_id": request_id, "simulation_time_s": episode_step * dt,
                           "response": str(response_path), "action_sha256": file_sha256(response["action_npz"]),
                           "inference_latency_s": response["inference_latency_s"], "executed_steps": 0}
            report["inference_calls"].append(call_record)
            report["status"] = "recording"
            for action_index in range(30):
                desired = commanded.copy()
                for group in JOINT_GROUPS:
                    value = actions[group][0, action_index]
                    if not np.isfinite(value).all():
                        raise RuntimeError("Nonfinite predicted target")
                    desired[group_indices[group]] = value
                bounded = np.clip(desired, lower, upper)
                clipping_count += int(np.count_nonzero(desired != bounded))
                trace_log.write(json.dumps({"time_s": episode_step * dt, "call": call_index, "action_index": action_index,
                                            "raw_joint_targets_rad": desired.tolist(), "bounded_joint_targets_rad": bounded.tolist(),
                                            "base_height_command_not_executed": actions["base_height_command"][0, action_index].tolist(),
                                            "navigate_command_not_executed": actions["navigate_command"][0, action_index].tolist()}) + "\n")
                for _ in range(steps_per_action):
                    if episode_step >= total_steps:
                        break
                    delta = bounded - commanded
                    slew = args.max_joint_speed * dt
                    slew_count += int(np.count_nonzero(np.abs(delta[executed_indices]) > slew))
                    commanded[executed_indices] += np.clip(delta[executed_indices], -slew, slew)
                    task.apply_joint_targets(dict(zip(names, commanded.tolist())))
                    report["actions_applied_to_robot"] = True
                    SimulationManager.step(update_fabric=SimulationManager.is_fabric_enabled())
                    episode_step += 1
                    if episode_step % steps_per_frame == 0:
                        frame, _ = camera.capture(SimulationManager, episode_step, dt)
                        q = as_array(task.robot.get_dof_positions())[0].copy()
                        if not np.isfinite(q).all():
                            raise RuntimeError("Nonfinite actual robot state")
                        all_q.append(q)
                        all_targets.append(commanded.copy())
                        frame_times.append(episode_step * dt)
                        max_frame_change = max(max_frame_change, float(np.abs(frame.astype(np.int16) - preview.astype(np.int16)).mean()))
                        annotated = Image.fromarray(frame)
                        draw = ImageDraw.Draw(annotated)
                        draw.rectangle((0, 0, args.width, 38), fill=(18, 22, 29))
                        draw.text((16, 7), f"GR00T N1.6  |  Task 1 / Persona {args.persona}  |  Isaac Sim", font=font, fill=(242, 245, 250))
                        draw.rectangle((0, args.height - 38, args.width, args.height), fill=(18, 22, 29))
                        draw.text((16, args.height - 31), f"Sim {episode_step * dt:05.2f}s  |  Inference {call_index + 1:02d}  |  Fixed base; inference waits omitted", font=font, fill=(223, 230, 238))
                        encoder.stdin.write(np.asarray(annotated).tobytes())
                        if frame_count % (args.fps * 3) == 0:
                            annotated.save(out / f"frame_{frame_count:04d}.png")
                        frame_count += 1
                call_record["executed_steps"] += 1
                if episode_step >= total_steps:
                    break
            trace_log.flush()
            report["video"]["frames_written"] = frame_count
            report["simulation_time_s"] = episode_step * dt
            atomic_json(report_path, report)
            print(json.dumps({"event": "chunk_executed", "call": call_index, "simulation_time_s": episode_step * dt,
                              "inference_s": response["inference_latency_s"], "frames": frame_count}), flush=True)
            call_index += 1

        atomic_json(exchange / "stop.json", {"status": "stop"})
        worker.wait(timeout=30)
        if worker.returncode:
            raise RuntimeError("Model worker exited with error")
        encoder.stdin.close()
        if encoder.wait(timeout=60):
            raise RuntimeError("Video encoder failed; see ffmpeg.log")
        if frame_count != total_frames:
            raise RuntimeError("Video frame count mismatch")
        actual_q = np.stack(all_q)
        np.savez_compressed(out / "robot_motion.npz", joint_names=np.asarray(names),
                            time_s=np.asarray(frame_times), joint_positions_rad=actual_q,
                            commanded_joint_targets_rad=np.stack(all_targets))
        excursions = np.ptp(np.vstack([initial_q, actual_q]), axis=0)
        motion = {name: float(excursions[i]) for i, name in enumerate(names) if name in executed_names}
        if max(motion.values()) < .02 or max_frame_change < .1:
            raise RuntimeError("Recording contains no meaningful measured robot motion")
        annotated.save(out / "final.png")
        report.update(status="ok", actions_applied_to_robot=True,
                      measured_joint_excursion_rad=motion, max_rgb_change_from_initial=max_frame_change,
                      joint_limit_clipped_target_values=clipping_count, rate_limited_joint_tick_values=slew_count,
                      inference_call_count=call_index,
                      execution_note=f"Decoded absolute joint targets, joint limits and a {args.max_joint_speed:g} rad/s position-target slew limit; PhysX drive integration. Legs held at reset targets, root anchor retained.")
        report["video"].update(path=str(video_path), duration_s=frame_count / args.fps,
                               frame_count=frame_count, sha256=file_sha256(video_path))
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
        for stream in (worker_log, encoder_log, trace_log):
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
