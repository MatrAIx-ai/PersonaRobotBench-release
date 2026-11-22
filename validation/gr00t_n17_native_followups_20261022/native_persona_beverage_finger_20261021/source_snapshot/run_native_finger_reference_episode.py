#!/usr/bin/env python3
"""One native task episode using N1.7 and measured head RGB/joints, on CS01."""

import argparse
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path('/dev/shm/personarobotbench_gr00t_20261019/repo')
sys.path.insert(0, str(ROOT))
from persona_robot_bench.gr00t_n17.wire import atomic_json, file_sha256  # noqa: E402 - allow direct execution from scripts/


def measured_object_state(task):
    """Read-only observer adapter; never used for actions or native scoring."""
    if hasattr(task, "object_state"):
        return task.object_state()
    if getattr(task, "config", {}).get("task_id") == 87:
        obs = task.observations()
        result = {
            "speaker": {
                "position": obs["speaker_position_m"],
                "orientation_wxyz": obs["speaker_orientation_wxyz"],
            }
        }
        for name, row in obs["fixture_world_states"].items():
            result[name] = {
                "position": row["position_m"],
                "orientation_wxyz": row["orientation_wxyz"],
            }
        return result
    raise ValueError("Task lacks a supported read-only object observer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--persona", required=True)
    parser.add_argument("--instruction-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument(
        "--gpu", type=int, default=3, help="Physical renderer GPU index"
    )
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--url", default="http://127.0.0.1:5578")
    parser.add_argument(
        "--sensor-smoke",
        action="store_true",
        help="No model/actions; never counted as a model rollout",
    )
    parser.add_argument("--execute-steps", type=int, choices=range(1, 41), default=8)
    parser.add_argument("--target-rate-rad-s", type=float, default=2.0)
    parser.add_argument(
        "--policy-prompt-file",
        type=Path,
        help="Explicit exploratory prompt override; original compiled persona binding remains verified and archived",
    )
    parser.add_argument("--tool-y-deg", type=float, default=0.0)
    parser.add_argument(
        "--action-mode",
        choices=("joint", "eef_ik_position", "eef_ik_pose"),
        default="joint",
    )
    parser.add_argument("--camera-view", choices=("head", "overview"), default="head")
    parser.add_argument("--camera-resolution", type=int, nargs=2, default=(320, 240))
    parser.add_argument("--camera-focal-mm", type=float)
    parser.add_argument("--record-overview", action="store_true")
    parser.add_argument("--camera-aim-target", type=float, nargs=3)
    args = parser.parse_args()
    if args.camera_aim_target is not None and not all(
        math.isfinite(v) for v in args.camera_aim_target
    ):
        parser.error("camera aim target must contain finite world coordinates")
    if not math.isfinite(args.tool_y_deg):
        parser.error("tool rotation must be finite")
    if any(x <= 0 or x > 1024 for x in args.camera_resolution):
        parser.error("camera dimensions must be in [1, 1024]")
    if args.camera_focal_mm is not None and (
        not math.isfinite(args.camera_focal_mm) or args.camera_focal_mm <= 0
    ):
        parser.error("camera focal length must be finite and positive")
    if not math.isfinite(args.target_rate_rad_s) or args.target_rate_rad_s <= 0:
        parser.error("target rate must be finite and positive")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("seconds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "report.json").exists():
        raise FileExistsError("Refusing to overwrite existing episode evidence")
    from persona_bridge.catalog import load_task
    from persona_bridge.runtime import (
        PublicPolicyContext,
        build_public_observation,
        load_compiled_instruction,
    )
    from scripts.background_paths import scene_path
    from scripts.probe_task_inference import (
        CameraCapture,
        as_array,
        configure_camera,
        robot_sample,
    )
    from persona_robot_bench.kinematics import (
        KinematicModel,
        extract_from_usd,
        pose_matrix,
    )

    spec = load_task(args.task)
    task_root = ROOT / "tasks" / spec.folder
    config = json.loads((task_root / "config/task.json").read_text())
    compiled = load_compiled_instruction(
        args.instruction_file,
        task_id=args.task,
        folder=spec.folder,
        persona=args.persona,
        config_instruction=config["instruction"],
    )
    policy_prompt = compiled.instruction
    prompt_override = None
    if args.policy_prompt_file:
        policy_prompt = args.policy_prompt_file.read_text().strip()
        if not policy_prompt:
            parser.error("policy prompt must be nonempty")
        prompt_override = {
            "file": str(args.policy_prompt_file.resolve()),
            "sha256": file_sha256(args.policy_prompt_file),
            "text": policy_prompt,
            "scope": "Exploratory user-authorized prompt variant; native persona and scorer unchanged",
        }
    scene = scene_path(task_root, scene_name=config.get("scene_name", spec.folder))
    dt = float(config.get("physics_dt", 1 / 120))
    period = round((1 / 30) / dt)
    if period < 1 or abs(period * dt - 1 / 30) > 1e-8:
        raise ValueError("30 Hz samples do not land on native physics ticks")
    steps = round(args.seconds / dt)
    if steps < 1 or abs(steps * dt - args.seconds) > 1e-8:
        raise ValueError("Episode duration must land on native physics ticks")
    report = {
        "status": "starting",
        "task_id": args.task,
        "folder": spec.folder,
        "persona": args.persona,
        "seed": args.seed,
        "seconds": args.seconds,
        "physics_dt": dt,
        "physics_steps_planned": steps,
        "sensor_smoke": args.sensor_smoke,
        "policy_parameters": {
            "execute_steps": args.execute_steps,
            "target_rate_rad_s": args.target_rate_rad_s,
            "tool_y_deg": args.tool_y_deg,
            "action_mode": args.action_mode,
        },
        "policy_prompt_override": prompt_override,
        "model_actions_applied": False,
        "native_task_success": None,
        "benchmark_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "hostname": os.uname().nodename,
        "gpu": args.gpu,
        "scene": str(scene),
        "initial_layout": "initial",
        "persona_bridge": compiled.report(),
        "interface": "persona_bridge_sensors_v1",
        "controller_scope": "fixed-base arm/hand/waist",
        "seed_scope": "model diffusion, Python, NumPy, torch; native initial layout, no layout randomization",
    }
    atomic_json(args.out / "report.json", report)
    app = camera = review_camera = None
    started = time.monotonic()
    exit_code = 1
    try:
        import numpy as np

        random.seed(args.seed)
        np.random.seed(args.seed)
        import faulthandler

        faulthandler.enable()
        from isaacsim import SimulationApp

        app = SimulationApp(
            {
                "headless": True,
                "hide_ui": True,
                "disable_viewport_updates": True,
                "width": 640,
                "height": 480,
                "active_gpu": args.gpu,
                "physics_gpu": args.gpu,
                "multi_gpu": False,
                "max_gpu_count": 1,
                "renderer": "RaytracedLighting",
                "anti_aliasing": 0,
                "samples_per_pixel_per_frame": 1,
                "sync_loads": True,
                "limit_cpu_threads": 4,
                "create_new_stage": True,
            }
        )
        import omni.timeline
        import omni.usd
        from pxr import UsdGeom
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from PIL import Image

        try:
            from importlib.metadata import version

            report["simulator_version"] = version("isaacsim")
        except Exception:
            report["simulator_version"] = "unknown"
        print("N17_PHASE opening_scene", flush=True)
        context = omni.usd.get_context()
        stage = context.get_stage()
        if (
            stage is None
            or Path(stage.GetRootLayer().realPath).resolve() != scene.resolve()
        ):
            if not context.open_stage(str(scene)):
                raise RuntimeError("Failed to open native initial scene")
            stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        for _ in range(20):
            app.update()
        sys.path.insert(0, str(ROOT / "tasks"))
        sys.path.insert(0, str(task_root))
        if args.task == 20:
            from persona_robot_bench.gr00t_n17.native import imported_supply_task

            task = imported_supply_task(args.persona)
        else:
            module = importlib.import_module("isaac_task")
            cls = getattr(module, "PersonalizedTask", None) or getattr(
                module, "SharedDeskTask", None
            )
            if cls is None:
                raise RuntimeError("Task lacks supported native robot adapter")
            task = cls(args.persona)
        print("N17_PHASE native_task_created", flush=True)
        from pxr import UsdPhysics

        authored_physics = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if prim.IsA(UsdPhysics.Scene)
        ]
        if not authored_physics:
            raise ValueError("Native scene has no authored physics scene")
        # Start from SimulationApp's blank stage, then open the native scene.
        # This delivers the stage-open event required by Isaac Sim 6 tracking.
        registered = [scene.path for scene in SimulationManager.get_physics_scenes()]
        if set(registered) != set(authored_physics):
            raise RuntimeError(
                f"Physics scene registration mismatch: {registered} != {authored_physics}"
            )
        SimulationManager.setup_simulation(dt=dt, device="cpu")
        report["physics_engine"] = SimulationManager.get_active_physics_engine()
        if report["physics_engine"] != "physx":
            raise ValueError("This experiment requires PhysX")
        report["registered_physics_scenes"] = {
            scene.path: scene.get_dt()
            for scene in SimulationManager.get_physics_scenes()
        }
        if any(
            abs(rate - dt) > 1e-10
            for rate in report["registered_physics_scenes"].values()
        ):
            raise ValueError("Native physics scene timestep differs from task config")
        print("N17_PHASE physics_configured", flush=True)
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        app.update()
        print("N17_PHASE timeline_ready", flush=True)
        SimulationManager.step()
        print("N17_PHASE first_physics_step", flush=True)
        if "reset_objects" in inspect.signature(task.reset).parameters:
            task.reset(reset_objects=True)
        else:
            task.reset()
        print("N17_PHASE reset_complete", flush=True)
        original_names = list(task.robot.dof_names)
        from pxr import Usd, UsdPhysics

        actuated = [
            prim.GetName()
            for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"))
            if prim.IsA(UsdPhysics.RevoluteJoint)
        ]
        from persona_robot_bench.gr00t_n17.native import joint_schema

        names = joint_schema(original_names, actuated)
        report["original_tensor_joint_names"] = original_names
        report["measured_joint_names"] = names
        report["additional_tensor_joint_names"] = sorted(set(names) - set(actuated))
        link_paths = list(task.robot.link_paths[0])
        links = RigidPrim(link_paths, reset_xform_op_properties=False)
        units = float(UsdGeom.GetStageMetersPerUnit(stage))
        if abs(units - 1.0) > 1e-8:
            raise ValueError("Adapter requires meter-valued native USD geometry")
        sample = robot_sample(task.robot, links, units)
        camera_config = dict(config)
        if args.camera_aim_target is not None:
            camera_config["preview_camera"] = dict(
                config["preview_camera"], target=args.camera_aim_target
            )
            report["camera_only_aim_override_world_m"] = args.camera_aim_target
        camera_info = configure_camera(
            stage,
            SimpleNamespace(
                camera=None,
                camera_view=args.camera_view,
                width=args.camera_resolution[0],
                height=args.camera_resolution[1],
            ),
            camera_config,
            link_paths,
            sample,
            units,
        )
        from pxr import Gf
        from scripts.probe_task_inference import camera_world_transform
        anchor_world, anchor_parent = camera_world_transform(stage, "/World/Robot/torso_link/d435_link", link_paths, sample, units)
        factory_local = Gf.Matrix4d().SetLookAt(Gf.Vec3d(.025,0,0), Gf.Vec3d(1.025,0,0), Gf.Vec3d(0,0,1)).GetInverse()
        camera_prim = stage.GetPrimAtPath(camera_info["prim_path"])
        xf = UsdGeom.Xformable(camera_prim)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(factory_local)
        if "initial_aim_target_stage_units" in camera_info:
            camera_info["baseline_aim_before_axis_override_world_m"] = camera_info.pop("initial_aim_target_stage_units")
        camera_info.pop("mount_offset_toward_target_m", None)
        camera_info["native_axis_forward_offset_m"] = .025
        report["camera_axis_override_ignores_task_aim"] = True
        camera_info.update(view="native_d435_axis_hypothesis", local_transform_row_major=[list(row) for row in factory_local], native_anchor_world_row_major=[list(row) for row in anchor_world], native_parent=anchor_parent, view_note="Read-only camera adaptation hypothesis: native d435_link +X optical forward,+Z up, .025m front offset. Not verified training extrinsics. Original scene/scoring unchanged.")
        if args.camera_focal_mm is not None:
            UsdGeom.Camera(
                stage.GetPrimAtPath(camera_info["prim_path"])
            ).GetFocalLengthAttr().Set(args.camera_focal_mm)
            camera_info["focal_length_override_mm"] = args.camera_focal_mm
        camera = CameraCapture(
            stage, camera_info["prim_path"], tuple(args.camera_resolution)
        )
        if args.record_overview:
            review_camera = (
                camera
                if args.camera_view == "overview"
                else CameraCapture(stage, "/World/Cameras/Overview", (640, 480))
            )
        overview_frames, overview_times, object_samples = [], [], []
        initial_objects = measured_object_state(task)
        initial_score = (
            task.score()
            if args.record_overview
            else {"success": None, "status": "not_evaluated"}
        )
        atomic_json(args.out / "initial_object_state.json", initial_objects)
        atomic_json(args.out / "initial_native_score.json", initial_score)
        report["initial_native_success"] = initial_score["success"]
        report["camera_resolution"] = list(args.camera_resolution)
        for _ in range(4):
            camera.capture(SimulationManager, 0, dt)
        report["camera"] = camera_info
        print("N17_PHASE fresh_camera_ready", flush=True)
        model_data = extract_from_usd(scene)
        atomic_json(args.out / "kinematics.baseline.json", model_data)
        from native_finger_reference import derive_reference
        model_data = derive_reference(model_data)
        report["derived_eef_reference"] = model_data["derived_reference_provenance"]
        atomic_json(args.out / "kinematics.json", model_data)
        model = KinematicModel(model_data)
        # Check FK against physical link measurements, independently of goals.
        q = dict(zip(names, sample["joint_positions_rad"].tolist()))
        index = {path.rsplit("/", 1)[-1]: i for i, path in enumerate(link_paths)}
        pelvis_i = index["pelvis"]
        base = pose_matrix(
            sample["link_positions_m"][pelvis_i],
            sample["link_orientations_wxyz"][pelvis_i],
        )
        report["fk_validation"] = {}
        for side in ("left", "right"):
            tip = f"{side}_wrist_yaw_link"
            i = index[tip]
            measured = np.linalg.inv(base) @ pose_matrix(
                sample["link_positions_m"][i], sample["link_orientations_wxyz"][i]
            )
            derived = model.fk(q, tip)
            error = float(np.linalg.norm(measured[:3, 3] - derived[:3, 3]))
            rotation_error = float(np.max(np.abs(measured[:3, :3] - derived[:3, :3])))
            report["fk_validation"][side] = {
                "position_error_m": error,
                "rotation_matrix_max_error": rotation_error,
            }
            if error > 0.005 or rotation_error > 0.01:
                raise ValueError("Native FK disagrees with live wrist pose")
        report["palm_reference_validation"] = {}
        for side in ("left", "right"):
            name = f"{side}_hand_palm_link"
            i = index[name]
            measured_palm = np.linalg.inv(base) @ pose_matrix(sample["link_positions_m"][i], sample["link_orientations_wxyz"][i])
            derived_palm = model.fk(q, name)
            position_error = float(np.linalg.norm(measured_palm[:3,3]-derived_palm[:3,3]))
            rotation_error = float(np.max(np.abs(measured_palm[:3,:3]-derived_palm[:3,:3])))
            report["palm_reference_validation"][side] = {"position_error_m":position_error,"rotation_matrix_max_error":rotation_error,"scope":"Physical palm mapping only, not proof of training-frame equivalence"}
            if position_error > .005 or rotation_error > .01:
                raise ValueError("Native physical palm does not match derived reference")
        report["finger_base_reference_validation"] = {}
        for side in ("left", "right"):
            indices = [index[f"{side}_hand_{finger}_0_link"] for finger in ("index", "middle")]
            world_midpoint = np.mean(sample["link_positions_m"][indices], axis=0)
            native_position = (np.linalg.inv(base) @ np.r_[world_midpoint, 1])[:3]
            derived_position = model.fk(q, f"{side}_finger_base_reference")[:3,3]
            error = float(np.linalg.norm(native_position-derived_position))
            report["finger_base_reference_validation"][side] = {"position_error_m":error,"scope":"Measured native finger-base midpoint only, not training calibration"}
            if error > .005:
                raise ValueError("Derived finger-base reference disagrees with native measurement")
        if not args.sensor_smoke:
            from native_finger_policy import SensorPolicy

            public_context = PublicPolicyContext(
                args.task, spec.folder, policy_prompt, tuple(names), dt
            )
            policy = SensorPolicy(
                public_context,
                url=args.url,
                out=args.out / "policy",
                seed=args.seed,
                model_path=args.out / "kinematics.json",
                execute_steps=args.execute_steps,
                target_rate_rad_s=args.target_rate_rad_s,
                tool_y_deg=args.tool_y_deg,
                action_mode=args.action_mode,
            )
        else:
            policy = None
        record = getattr(task, "record_step", None)
        before = getattr(task, "before_step", None) or getattr(task, "begin_step", None)
        if record:
            initial_trace = getattr(task, "trace", [])
            if not initial_trace:
                record(0.0)
            elif any(
                abs(float(row.get("time_s", 0.0))) > 1e-9 for row in initial_trace
            ):
                raise ValueError("Native reset retained nonzero-time trace samples")
        physics_start = int(SimulationManager.get_num_physics_steps())
        clock_start = float(SimulationManager.get_simulation_time())
        report["physics_clock_start_s"] = clock_start
        all_times, all_positions, all_targets = [], [], []
        current_targets = q.copy()
        captures = 0
        applied_targets = {}
        for step in range(steps):
            now = step * dt
            if step % period == 0:
                frame, capture = camera.capture(SimulationManager, step, dt)
                captures += 1
                if step == 0:
                    Image.fromarray(frame).save(args.out / "initial_head.png")
            # Policy input is measured robot state only. Calling observations()
            # here also copies the native scorer's growing history every tick.
            # The original native recorders and final score remain untouched.
            if review_camera and step % (period * 8) == 0:
                review_frame = (
                    frame.copy()
                    if review_camera is camera
                    else review_camera.capture(SimulationManager, step, dt)[0]
                )
                overview_frames.append(review_frame)
                overview_times.append(now)
                object_samples.append(
                    {
                        "time_s": now,
                        "objects": {
                            name: row
                            for name, row in measured_object_state(task).items()
                            if "position" in row
                        },
                    }
                )
            raw = {
                "robot": {
                    "joint_names": names,
                    "joint_positions_rad": as_array(task.robot.get_dof_positions())[
                        0
                    ].tolist(),
                },
                "cameras": {"head": frame},
                "camera_metadata": {"head": capture},
            }
            public = build_public_observation(
                raw, compiled, time_s=now, camera_names=("head",)
            )
            if policy:
                command = policy.step(public, dt)
                targets = command["joint_targets_rad"]
                applied_targets = targets
                task.apply_joint_targets(targets)
                current_targets.update(targets)
                report["model_actions_applied"] |= bool(targets)
            if step % (period * 30) == 0:
                print(
                    json.dumps(
                        {
                            "event": "episode_progress",
                            "time_s": now,
                            "model_inferences": policy.remote.calls if policy else 0,
                        }
                    ),
                    flush=True,
                )
            all_times.append(now)
            all_positions.append(public["robot"]["joint_positions_rad"])
            all_targets.append([current_targets[n] for n in names])
            if before:
                before(dt)
            SimulationManager.step(update_fabric=SimulationManager.is_fabric_enabled())
            if record:
                if "targets" in inspect.signature(record).parameters:
                    record(dt, targets=applied_targets)
                else:
                    record(dt)
        actual_steps = int(SimulationManager.get_num_physics_steps()) - physics_start
        clock_elapsed = float(SimulationManager.get_simulation_time()) - clock_start
        report["measured_physics_elapsed_s"] = clock_elapsed
        if abs(clock_elapsed - steps * dt) > 1e-6:
            raise RuntimeError(
                f"Native physics clock drift: {clock_elapsed} != {steps * dt}"
            )
        if actual_steps != steps:
            raise RuntimeError(
                f"Unrecorded physics advancement: {actual_steps} != {steps}"
            )
        all_times.append(steps * dt)
        all_positions.append(as_array(task.robot.get_dof_positions())[0].tolist())
        all_targets.append([current_targets[n] for n in names])
        final, _ = camera.capture(SimulationManager, steps, dt)
        Image.fromarray(final).save(args.out / "final_head.png")
        np.savez_compressed(
            args.out / "robot_motion.npz",
            joint_names=np.asarray(names),
            time_s=np.asarray(all_times),
            joint_positions_rad=np.asarray(all_positions, dtype=np.float32),
            commanded_targets_rad=np.asarray(all_targets, dtype=np.float32),
        )
        if review_camera:
            review_frame = (
                final.copy()
                if review_camera is camera
                else review_camera.capture(SimulationManager, steps, dt)[0]
            )
            overview_frames.append(review_frame)
            overview_times.append(steps * dt)
            object_samples.append(
                {
                    "time_s": steps * dt,
                    "objects": {
                        name: row
                        for name, row in measured_object_state(task).items()
                        if "position" in row
                    },
                }
            )
            atomic_json(args.out / "object_motion.json", object_samples)
            np.savez_compressed(
                args.out / "overview_frames.npz",
                frames=np.stack(overview_frames),
                time_s=np.asarray(overview_times),
            )
        native_files = []
        for field in ("trace", "rows", "history", "samples", "events"):
            history = getattr(task, field, None)
            if isinstance(history, list):
                filename = f"native_{field}.jsonl"
                with (args.out / filename).open("w") as stream:
                    for row in history:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                native_files.append(filename)
        atomic_json(args.out / "final_object_state.json", measured_object_state(task))
        if policy and policy.decoder.ik_diagnostics:
            atomic_json(args.out / "ik_diagnostics.json", policy.decoder.ik_diagnostics)
        result = task.score()
        atomic_json(args.out / "native_score.json", result)
        if type(result.get("success")) not in (bool, np.bool_):
            raise ValueError("Native scorer lacks a boolean success result")
        report["evidence_sha256"] = {
            name: file_sha256(args.out / name)
            for name in (
                "robot_motion.npz",
                "native_score.json",
                "kinematics.json",
                "initial_head.png",
                "final_head.png",
                "initial_object_state.json",
                "initial_native_score.json",
                "final_object_state.json",
            )
        }
        if review_camera:
            report["evidence_sha256"]["object_motion.json"] = file_sha256(
                args.out / "object_motion.json"
            )
            report["evidence_sha256"]["overview_frames.npz"] = file_sha256(
                args.out / "overview_frames.npz"
            )
        if (args.out / "ik_diagnostics.json").exists():
            report["evidence_sha256"]["ik_diagnostics.json"] = file_sha256(
                args.out / "ik_diagnostics.json"
            )
        native_files.append("kinematics.baseline.json")
        report["native_evidence_files"] = native_files
        for filename in native_files:
            report["evidence_sha256"][filename] = file_sha256(args.out / filename)
        report.update(
            status="sensor_smoke_ok" if args.sensor_smoke else "completed",
            physics_steps=steps,
            camera_captures=captures,
            native_task_success=bool(result["success"]),
            model_inferences=policy.remote.calls if policy else 0,
            measured_robot_samples=len(all_times),
            robot_recording_hz=1 / dt,
            joint_limit_clipped_values=policy.decoder.clipped if policy else 0,
            slew_limited_values=policy.slew_limited if policy else 0,
        )
        if policy and (not report["model_actions_applied"] or policy.remote.calls == 0):
            raise RuntimeError("Episode completed without model actuation")
        exit_code = 0
    except BaseException as error:
        report.update(
            status="infrastructure_error",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        traceback.print_exc()
    finally:
        if report["status"] == "starting":
            report.update(
                status="infrastructure_error", error="Episode ended before scoring"
            )
        report["wall_elapsed_s"] = time.monotonic() - started
        atomic_json(args.out / "report.json", report)
        if review_camera and review_camera is not camera:
            review_camera.close()
        if camera:
            camera.close()
        if app:
            app.close(exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
