#!/usr/bin/env python3
"""Task 18: actual Astra RGB decisions and native friction-grasp execution.

The model sees personalized language, robot RGB and proprioception. A separate
RGB-D/IK skill executes pick and place. The original task's measured trajectory
and contact evaluator remains isolated from both model and motor skill.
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
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/beverage_selection"
sys.path[:0] = [str(TASK), str(ROOT), str(ROOT / "tasks")]
from persona_bridge.astra import atomic_json, load_json
from scripts.probe_task_inference import CameraCapture, as_array, camera_world_transform, configure_camera, robot_sample
from scripts.record_gr00t_task_video import model_environment, stop_worker


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    from beverage_selection.record_episode import source_manifest
    result = source_manifest()
    for name in ("scripts/record_beverage_polished.py", "scripts/visual_bottle_controller.py",
                 "scripts/bottle_depth_grounding.py", "scripts/visual_press_controller.py", "scripts/codex_bottle_worker.py",
                 "persona_bridge/astra_manipulation.py", "persona_bridge/astra.py",
                 "scripts/probe_task_inference.py", "scripts/robot_video_composite.py",
                 "scripts/record_gr00t_task_video.py"):
        if (ROOT / name).is_file():
            result[name] = sha(ROOT / name)
    for path in [*(ROOT / "persona_bridge").glob("*.py"), ROOT / "scripts/task_registry.py"]:
        result[str(path.relative_to(ROOT))] = sha(path)
    from scripts.presentation_provenance import add_presentation_sources
    add_presentation_sources(result)
    return result


def write_gzip(path, value):
    with Path(path).open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
            compressed.write(json.dumps(value, separators=(",", ":"), allow_nan=False).encode())


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--persona", choices=("A", "B"), default="A")
    p.add_argument("--preview-only", action="store_true")
    p.add_argument("--baseline-probe", action="store_true", help="Explicit privileged-state diagnostic, no Astra claim")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--max-steps", type=int, default=15000)
    p.add_argument("--fps", type=int, choices=(10, 15, 20, 30), default=15)
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--worker-python", type=Path, default=ROOT / ".runtime/astra-client/bin/python")
    p.add_argument("--response-timeout", type=float, default=240.)
    p.add_argument("--ffmpeg", type=Path)
    a = p.parse_args()
    if not 120 <= a.max_steps <= 24000:
        p.error("--max-steps must be 120..24000")
    if not math.isfinite(a.response_timeout) or not 1 <= a.response_timeout <= 900:
        p.error("Response timeout must be 1..900 seconds")
    if a.ffmpeg is None and not (a.no_video or a.preview_only):
        a.ffmpeg = Path(json.loads((ROOT / ".runtime/video_tools.json").read_text())["ffmpeg"])
    a.output = a.output.resolve()
    return a


def main():
    args = arguments()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    for name in ("inputs", "exchange", "observations"):
        (out / name).mkdir()
    for command in (["export-case", "--task", "18", "--case", args.persona, "--output", str(out / "inputs/profile.json")],
                    ["compile", "--task", "18", "--profile", str(out / "inputs/profile.json"), "--output", str(out / "inputs/instruction.json")]):
        subprocess.run(["python3", "-m", "persona_bridge", *command], cwd=ROOT, env=model_environment(), check=True)
    config = json.loads((TASK / "config/task.json").read_text())
    from persona_bridge.runtime import load_compiled_instruction
    compiled = load_compiled_instruction(out / "inputs/instruction.json", task_id=18,
        folder="beverage_selection", persona=args.persona, config_instruction=config["instruction"])
    dt = config["physics_dt"]
    stride = round(1 / (dt * args.fps))
    scene = ROOT / "presentation/scenes/beverage_selection_polished.usda"
    report = {"schema_version": 1, "status": "starting", "task_id": 18, "persona": args.persona,
        "created_utc": datetime.now(timezone.utc).isoformat(), "model": "gpt-6-astra",
        "real_model_inference": not args.preview_only and not args.baseline_probe, "inference_transport": "Codex CLI via local SSH broker",
        "scope": "RGB-selected bottle and receiving surface; RGB-D and native G1 friction-grasp IK skill",
        "raw_instruction": config["instruction"], "instruction": compiled.instruction,
        "scene": str(scene.relative_to(ROOT)), "scene_sha256": sha(scene), "source_sha256": source_hashes(),
        "physics_dt": dt, "simulator": "Isaac Sim 6", "baseline_diagnostic": args.baseline_probe,
        "inference_calls": [], "skills": [], "video": {"fps": args.fps, "resolution": [1920, 1080],
        "time_basis": "simulation time; API waits omitted"}}
    started = time.monotonic()
    app = task = ego = third = depth_annotation = worker = encoder = None
    worker_log = encoder_log = camera_log = video_log = None
    exit_code = 1
    commands = []
    try:
        atomic_json(out / "report.json", report)
        from isaacsim import SimulationApp
        saved_argv = sys.argv
        sys.argv = sys.argv[:1]
        app = SimulationApp({"headless": True, "hide_ui": True, "disable_viewport_updates": True,
            "width": 1440, "height": 810, "active_gpu": 3, "extra_args": ["--allow-root", "--/rtx/verifyDriverVersion/enabled=false"], "physics_gpu": 0, "multi_gpu": False,
            "max_gpu_count": 1, "renderer": "RealTimePathTracing", "max_bounces": 3,
            "max_specular_transmission_bounces": 1, "max_volume_bounces": 0,
            "samples_per_pixel_per_frame": 1, "anti_aliasing": 4, "denoiser": False, "sync_loads": True})
        sys.argv = saved_argv
        import numpy as np
        from PIL import Image
        import carb.settings
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
        from isaacsim.core.simulation_manager import SimulationManager
        from beverage_selection._support.scene_setup import configure_stage
        from beverage_selection._support.kinematics import USDJointKinematics
        from beverage_selection.trajectory import evaluate_trace
        from beverage_selection.motion_quality import assess
        from scripts.robot_video_composite import RobotVideoCompositor

        context = omni.usd.get_context()
        if not context.open_stage(str(scene)):
            raise RuntimeError("Cannot open furnished Task 18")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if stage.GetCompositionErrors():
            raise RuntimeError("Scene composition failed")
        configure_stage(stage)
        for prim in stage.Traverse():
            if prim.GetName().endswith("_Appearance") and prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        SimulationManager.setup_simulation(dt=dt, device="cpu")
        omni.timeline.get_timeline_interface().play()
        app.update()
        for _ in range(5):
            SimulationManager.step()
        from beverage_selection.isaac_task import PersonalizedTask
        task = PersonalizedTask(args.persona)
        task.reset()
        settings = carb.settings.get_settings()
        settings.set_bool("/app/player/playSimulations", False)
        home_contacts = []
        for i in range(60):
            task.ledger.begin_step(i - 60, dt)
            task.contact_audit.begin("reset_settle", i - 60)
            SimulationManager.step()
            if i >= 48:
                home_contacts.extend(e for e in task.contact_audit.current if not (
                    "/World/Floor" in e["actors"] and any(p.endswith("_ankle_roll_link") for p in e["actors"])))
        task.record_step(0.)
        task.trace[0]["physics_time_s"] = 0.
        initial = copy.deepcopy(task.trace[0])
        names = list(task.robot.dof_names)
        link_paths = list(task.robot.link_paths[0])
        links = task.robot_links
        units = float(UsdGeom.GetStageMetersPerUnit(stage))
        sample = robot_sample(task.robot, links, units)
        initial_q = dict(zip(names, sample["joint_positions_rad"].tolist()))
        kin = USDJointKinematics(stage)
        limits = {n: (j.lower, j.upper) for n, j in kin.by_name.items() if j.movable}
        camera_config = copy.deepcopy(config)
        camera_config["preview_camera"]["target"] = [.0, -.12, .93]
        camera_info = configure_camera(stage, SimpleNamespace(camera=None, camera_view="head", width=960, height=720),
            camera_config, link_paths, sample, units)
        head_camera = UsdGeom.Camera(stage.GetPrimAtPath(camera_info["prim_path"]))
        head_camera.GetFocalLengthAttr().Set(8.)
        ego = CameraCapture(stage, camera_info["prim_path"], (960, 720))
        depth_annotation = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        depth_annotation.attach(ego.product)
        third_path = "/World/Cameras/AstraBeverageThirdPerson"
        view = UsdGeom.Camera.Define(stage, third_path)
        eye, target = (-1.50, -1.90, 1.85), (-.02, -.10, .97)
        view.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        view.CreateFocalLengthAttr(27.)
        view.CreateHorizontalApertureAttr(30.)
        view.CreateVerticalApertureAttr(30. * 810 / 1440)
        view.CreateClippingRangeAttr(Gf.Vec2f(.03, 100.))
        third = CameraCapture(stage, third_path, (1440, 810))
        app.reset_render_settings()
        settings.set("/rtx/rendermode", "RealTimePathTracing")
        settings.set_int("/rtx/post/aa/op", 4)
        settings.set_bool("/rtx-transient/dlssg/enabled", False)
        settings.set_bool("/rtx/hydra/supportMultiTickRate", True)
        camera_log = (out / "camera_timing.jsonl").open("w")
        video_log = (out / "video_frames.jsonl").open("w")
        compositor = RobotVideoCompositor(model_label="Astra + RGB-D grasp skill", task_label=f"Task 18 / Persona {args.persona}")

        def capture(step):
            # Both products share the same freshly evaluated render graph.
            rgb, timing = ego.capture(SimulationManager, step, dt)
            view_rgb = np.asarray(third.annotator.get_data())
            if view_rgb.dtype != np.uint8 or view_rgb.shape[:2] != (810, 1440) or view_rgb.ndim != 3:
                raise RuntimeError("Third-person RGB texture is not ready")
            view_rgb = view_rgb[..., :3].copy()
            depth = np.asarray(depth_annotation.get_data()).copy()
            if depth.shape != (720, 960):
                raise RuntimeError("Depth texture is not aligned with robot RGB")
            camera_log.write(json.dumps({"camera": "head_and_third_same_graph", **timing}) + "\n")
            measured = robot_sample(task.robot, links, units)
            world, parent = camera_world_transform(stage, camera_info["prim_path"], link_paths, measured, units)
            parent_index = link_paths.index(parent)
            optical = np.asarray(world, dtype=float).T @ np.diag([1., -1., -1., 1.])
            optical[:3, 3] *= units
            calibration = {"intrinsics": {"fx": 960 * head_camera.GetFocalLengthAttr().Get() / head_camera.GetHorizontalApertureAttr().Get(),
                "fy": 720 * head_camera.GetFocalLengthAttr().Get() / head_camera.GetVerticalApertureAttr().Get(), "cx": 479.5, "cy": 359.5},
                "camera_world_opencv": optical.tolist(), "native_link": parent,
                "measured_parent_link_pose": {"position_m": measured["link_positions_m"][parent_index].tolist(),
                    "orientation_wxyz": measured["link_orientations_wxyz"][parent_index].tolist()},
                "depth_type": "distance_to_image_plane", "depth_units": "meters", **timing}
            return rgb, view_rgb, depth, measured, calibration

        for attempt in range(12):
            try:
                rgb, view_rgb, depth, measured, calibration = capture(0)
                break
            except RuntimeError as error:
                if not any(s in str(error) for s in ("empty or unexpected image: (0,)", "texture")) or attempt == 11:
                    raise
        for _ in range(3):
            rgb, view_rgb, depth, measured, calibration = capture(0)
        if min(float(rgb.std()), float(view_rgb.std())) < 5:
            raise RuntimeError("Blank camera image")
        report.update(initial_state=initial, initial_state_sha256=hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest(),
            camera={"head": camera_info, "initial_calibration": calibration, "third_person_eye": eye, "third_person_target": target},
            robot_joint_count=len(names))
        report["camera"]["head"].update(focal_length_mm=float(head_camera.GetFocalLengthAttr().Get()),
            horizontal_aperture_mm=float(head_camera.GetHorizontalApertureAttr().Get()),
            vertical_aperture_mm=float(head_camera.GetVerticalApertureAttr().Get()),
            resolution=[960, 720], intrinsics=calibration["intrinsics"])
        Image.fromarray(rgb).save(out / "initial_robot_camera.png")
        Image.fromarray(view_rgb).save(out / "initial_third_person.png")
        np.save(out / "initial_depth_m.npy", depth)
        atomic_json(out / "initial_camera.json", calibration)
        first = compositor.compose(third_person=Image.fromarray(view_rgb), inference_input=Image.fromarray(rgb),
            simulation_time_s=0., inference_count=0, input_time_s=0., command="Initial furnished scene",
            live_robot_view=Image.fromarray(rgb), live_time_s=0., instruction=compiled.instruction)
        first.save(out / "initial.png")
        print(json.dumps({"event": "preview_ready", "path": str(out / "initial.png")}), flush=True)
        atomic_json(out / "report.json", report)
        if args.preview_only:
            report["status"], exit_code = "preview_only", 0
            return 0

        if args.baseline_probe:
            from beverage_selection.native_policy import NativeGraspPolicy
            baseline = NativeGraspPolicy(task)
        else:
            from persona_bridge.astra_manipulation import validate_manipulation_action
            from scripts.visual_bottle_controller import VisualBottleController
            from scripts.bottle_depth_grounding import estimate_bottle, estimate_place_region
            baseline = None
            worker_log = (out / "worker.log").open("w")
            worker = subprocess.Popen([str(args.worker_python), str(ROOT / "scripts/codex_bottle_worker.py"),
                "--exchange-dir", str(out / "exchange"), "--base-url", args.base_url, "--api-key-env", args.api_key_env,
                "--timeout", "1800", "--api-timeout", str(args.response_timeout), "--max-retries", "0"],
                cwd=ROOT, env=model_environment(), stdout=worker_log, stderr=subprocess.STDOUT, start_new_session=True)
        if not args.no_video:
            encoder_log = (out / "ffmpeg.log").open("w")
            encoder = subprocess.Popen([str(args.ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "1920x1080", "-framerate", str(args.fps),
                "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-threads", "2", str(out / "rollout.mp4")], stdin=subprocess.PIPE, stderr=encoder_log)
        start_step, start_time = int(SimulationManager.get_num_physics_steps()), float(SimulationManager.get_simulation_time())
        step = frames = decision_count = 0
        stage_name, phase = "pick", "initial"
        intent, input_time, submitted = "Choose the preferred drink", 0., rgb.copy()
        motor = None
        active = policy_done = False
        previous_status = None
        targets = initial_q.copy()
        max_measured_violation = 0.
        phase_history = []
        sensor_history = []
        picked_radius_m = None
        last_phase = None
        while step < args.max_steps:
            if baseline is None and not active and not policy_done:
                if decision_count >= 5:
                    raise RuntimeError("Decision budget exhausted")
                rgb, view_rgb, depth, measured, calibration = capture(step)
                obs = out / "observations" / f"{decision_count:03d}"
                obs.mkdir()
                np.savez_compressed(obs / "sensors.npz", rgb=rgb, joint_names=np.asarray(names),
                    joint_positions_rad=measured["joint_positions_rad"][None], joint_velocities_rad_s=measured["joint_velocities_rad_s"][None],
                    time_s=np.asarray([step * dt]))
                np.save(obs / "depth_m.npy", depth)
                Image.fromarray(rgb).save(obs / "robot_camera.png")
                atomic_json(obs / "camera.json", calibration)
                submitted, input_time = rgb.copy(), step * dt
                request_id = uuid.uuid4().hex
                response_path = out / "exchange" / f"response_{decision_count:03d}.json"
                available = {"pick": ["pick_bottle", "finish"], "place": ["place_bottle", "finish"], "finish": ["finish"]}[stage_name]
                request = {"schema_version": "1.0", "status": "ready", "request_id": request_id,
                    "instruction": compiled.instruction, "available_skills": available,
                    "observation_npz": str(obs / "sensors.npz"), "response_path": str(response_path)}
                if previous_status:
                    request["previous_skill_status"] = previous_status
                atomic_json(out / "exchange" / f"request_{decision_count:03d}.json", request)
                print(json.dumps({"event": "astra_request", "index": decision_count, "time_s": step * dt}), flush=True)
                deadline = time.monotonic() + args.response_timeout
                while not response_path.exists():
                    if worker.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Astra worker exited or timed out")
                    time.sleep(.1)
                response = load_json(response_path.read_bytes())
                if response.get("status") != "ok" or response.get("request_id") != request_id:
                    raise RuntimeError("Astra response failed validation; see worker artifacts")
                action = validate_manipulation_action(response["action"], 960, 720, available)
                report["inference_calls"].append(response)
                print(json.dumps({"event": "decision", "action": action}), flush=True)
                intent = action["intent"]
                decision_count += 1
                if action["skill"] == "finish":
                    policy_done = True
                elif action["skill"] == "pick_bottle":
                    box = action["target_box"]
                    grounding = estimate_bottle(rgb, depth, [box[k] for k in ("x_min", "y_min", "x_max", "y_max")],
                        action["target_pixel"], calibration["intrinsics"], np.asarray(calibration["camera_world_opencv"]))
                    motor = VisualBottleController(stage, dict(zip(names, measured["joint_positions_rad"].tolist())))
                    motor.start_pick(grounding["center_world_m"], grasp_height_m=grounding["grasp_point_world_m"][2], bottle_bottom_z_m=grounding["base_z_m"])
                    picked_radius_m = grounding["radius_m"]
                    active = True
                    report["skills"].append({"decision_index": decision_count - 1, "time_s": step * dt, "action": action, "grounding": grounding})
                else:
                    grounding = estimate_place_region(rgb, depth, action["target_pixel"], calibration["intrinsics"],
                        np.asarray(calibration["camera_world_opencv"]), history=sensor_history, object_radius_m=picked_radius_m)
                    grounding["history_decision_indices"] = [item["decision_index"] for item in sensor_history]
                    motor.start_place(grounding["point_world_m"])
                    active = True
                    report["skills"].append({"decision_index": decision_count - 1, "time_s": step * dt, "action": action, "grounding": grounding})
                sensor_history.append({"rgb": rgb.copy(), "depth": depth.copy(), "intrinsics": calibration["intrinsics"],
                    "camera_world_opencv": np.asarray(calibration["camera_world_opencv"]), "decision_index": decision_count - 1})
                atomic_json(out / "report.json", report)

            if baseline is not None:
                command = baseline.step(task.observations(), dt)
            elif active:
                command = motor.step(dt)
            else:
                command = {"joint_targets_rad": targets, "phase": "model_finished", "done": True}
            targets.update(command["joint_targets_rad"])
            phase = command["phase"]
            for name, value in targets.items():
                if name not in limits or not math.isfinite(value) or not limits[name][0] - 1e-5 <= value <= limits[name][1] + 1e-5:
                    raise RuntimeError("Joint drive exceeds native limits")
            if phase != last_phase:
                phase_history.append({"phase": phase, "time_s": step * dt})
                print(json.dumps({"event": "phase", "phase": phase, "time_s": step * dt}), flush=True)
                last_phase = phase
            task.phase = phase
            task.apply_joint_targets(targets)
            task.before_step(dt)
            SimulationManager.step()
            task.record_step(dt)
            step += 1
            task.trace[-1]["physics_time_s"] = float(SimulationManager.get_simulation_time()) - start_time
            commands.append({"step": step - 1, "phase": phase, "joint_targets_rad": targets.copy()})
            for name, value in task.trace[-1]["joints"].items():
                lo, hi = limits[name]
                max_measured_violation = max(max_measured_violation, lo - value, value - hi)
            if active and command["done"]:
                active, previous_status = False, "executed"
                report["skills"][-1]["completed_time_s"] = step * dt
                stage_name = "place" if stage_name == "pick" else "finish"
                report["controller"] = motor.metadata()
                atomic_json(out / "report.json", report)
            if baseline is not None:
                policy_done = bool(command["done"])
            if step % stride == 0 and not args.no_video:
                rgb, view_rgb, _, _, _ = capture(step)
                frame = compositor.compose(third_person=Image.fromarray(view_rgb), inference_input=Image.fromarray(submitted),
                    simulation_time_s=step * dt, inference_count=len(report["inference_calls"]), input_time_s=input_time,
                    command=intent, live_robot_view=Image.fromarray(rgb), live_time_s=step * dt, instruction=compiled.instruction,
                    status=f"{phase} | Native friction grasp + RGB-D/IK | Simulation time; API waits omitted")
                encoder.stdin.write(frame.tobytes())
                video_log.write(json.dumps({"frame_index": frames, "physics_step": step, "time_s": step * dt,
                    "latest_model_decision_index": decision_count - 1, "model_input_time_s": input_time,
                    "submitted_rgb_sha256": hashlib.sha256(submitted.tobytes()).hexdigest(),
                    "live_head_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                    "third_person_rgb_sha256": hashlib.sha256(view_rgb.tobytes()).hexdigest(),
                    "composite_rgb_sha256": hashlib.sha256(frame.tobytes()).hexdigest()}) + "\n")
                frames += 1
                if step % round(5 / dt) == 0:
                    frame.save(out / f"frame_{step:05d}.jpg", quality=90)
            if policy_done and step % stride == 0:
                break

        rgb, view_rgb, _, _, _ = capture(step)
        final = compositor.compose(third_person=Image.fromarray(view_rgb), inference_input=Image.fromarray(submitted),
            simulation_time_s=step * dt, inference_count=len(report["inference_calls"]), input_time_s=input_time,
            command=intent, live_robot_view=Image.fromarray(rgb), live_time_s=step * dt, instruction=compiled.instruction)
        final.save(out / "final.png")
        Image.fromarray(rgb).save(out / "final_robot_camera.png")
        Image.fromarray(view_rgb).save(out / "final_third_person.png")
        result = task.score()
        wrong = evaluate_trace(task.trace, "B" if args.persona == "A" else "A")
        motion = assess(task.trace, commands, "baseline", dt)
        roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        integrity = {"exact_physics_clock": int(SimulationManager.get_num_physics_steps()) - start_step == step
                and abs(float(SimulationManager.get_simulation_time()) - start_time - step * dt) < 1e-6,
            "initial_home_clear_of_contacts": not home_contacts,
            "source_files_unchanged": source_hashes() == report["source_sha256"],
            "no_unexpected_robot_contacts": not any(r["unexpected_contacts"] for r in task.trace),
            "robot_measured_limits_within_1mrad": max_measured_violation <= .001,
            "policy_completed": policy_done, "motion_quality": motion["passed"],
            "opposite_persona_fails": not wrong["success"],
            "explicit_self_collision_enabled": bool(roots) and all(PhysxSchema.PhysxArticulationAPI(p).GetEnabledSelfCollisionsAttr().Get() for p in roots)}
        report.update(status="ok", success=bool(result["success"] and all(integrity.values())), evaluation=result,
            wrong_persona_evaluation=wrong, runtime_checks=integrity, motion_quality=motion,
            physics_steps=step, duration_s=step * dt, phase_history=phase_history,
            max_measured_limit_violation_rad=max_measured_violation, inference_call_count=len(report["inference_calls"]))
        if motor is not None:
            report["controller"] = motor.metadata()
        if baseline is not None:
            report["baseline_ik_reports"] = baseline.ik_reports
        for filename, data in (("trace.json.gz", task.trace), ("contact_events.json.gz", task.ledger.events),
                               ("global_contacts.json.gz", task.contact_audit.events), ("commands.json.gz", commands)):
            write_gzip(out / filename, data)
        if encoder:
            encoder.stdin.close()
            if encoder.wait(timeout=60):
                raise RuntimeError("Video encoding failed")
            encoder = None
            report["video"].update(file="rollout.mp4", frame_count=frames, duration_s=frames / args.fps, sha256=sha(out / "rollout.mp4"))
        print(json.dumps({"event": "completed", "success": report["success"], "native_success": result["success"],
                          "runtime_checks": integrity, "metrics": result["metrics"]}), flush=True)
        exit_code = 0
        return 0
    except Exception as error:
        import traceback
        report.update(status="error", error_type=type(error).__name__, error=str(error))
        traceback.print_exc()
        if task is not None and task.trace:
            write_gzip(out / "trace.json.gz", task.trace)
            write_gzip(out / "commands.json.gz", commands)
            write_gzip(out / "contact_events.json.gz", task.ledger.events)
            write_gzip(out / "global_contacts.json.gz", task.contact_audit.events)
        return 1
    finally:
        atomic_json(out / "exchange/stop.json", {"status": "stop"})
        stop_worker(worker)
        if encoder is not None and encoder.poll() is None:
            try:
                encoder.stdin.close()
                encoder.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                encoder.kill()
                encoder.wait()
        for stream in (worker_log, encoder_log, camera_log, video_log):
            if stream:
                stream.close()
        report["wall_elapsed_s"] = time.monotonic() - started
        atomic_json(out / "report.json", report)
        if depth_annotation:
            depth_annotation.detach()
        for camera in (ego, third):
            if camera:
                camera.close()
        if task is not None:
            task.ledger.close()
        if app:
            app.close(exit_code=exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
