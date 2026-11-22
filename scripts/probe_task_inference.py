"""Capture real Task 1/18 sensors for a separate GR00T inference process.

Run with Isaac Sim 6's Python launcher. The model's response is recorded only:
no predicted action is applied and no task-success evaluation is performed.
Use --validate-only with ordinary Python to check inputs without starting Isaac.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid


REPOSITORY = Path(__file__).resolve().parents[1]
SCOPE = "Real simulator sensors and optional model inference; no model action execution or task-success claim."


def atomic_json(path, payload):
    """Publish a complete message, so another process never reads partial JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def gpu_snapshot(phase, gpu):
    """Use the driver utility without importing torch or reserving CUDA memory."""
    result = {"phase": phase, "unix_time_s": time.time(), "probe_pid": os.getpid()}
    queries = {
        "gpus": ("--query-gpu", ["index", "name", "memory.total", "memory.used", "memory.free", "utilization.gpu"]),
        "compute_processes": ("--query-compute-apps", ["pid", "process_name", "used_gpu_memory"]),
    }
    for label, (option, fields) in queries.items():
        try:
            completed = subprocess.run(
                ["nvidia-smi", "--id=" + str(gpu), option + "=" + ",".join(fields),
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True,
            )
            result[label] = [dict(zip(fields, (value.strip() for value in row)))
                             for row in csv.reader(completed.stdout.splitlines()) if row]
        except (OSError, subprocess.SubprocessError) as exc:
            result[label + "_error"] = str(exc)
    result["units"] = {"memory": "MiB", "utilization.gpu": "percent"}
    print(json.dumps({"event": "gpu_memory", **result}), flush=True)
    return result


def read_response(path, request_id):
    """Ignore stale requests; require a complete response from this invocation."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("request_id") != request_id:
        return None
    if payload.get("status") not in ("ok", "success", "error", "failed", "blocked"):
        raise ValueError("Inference response requires status ok/success/error/failed/blocked")
    # Reject nonfinite output before retaining it as an artifact.
    json.dumps(payload, allow_nan=False)
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=(1, 18), default=1)
    parser.add_argument("--persona", default="A", help="Legacy case matching the compiled instruction")
    parser.add_argument("--instruction-file", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/local_gr00t_probe"))
    parser.add_argument("--exchange-dir", type=Path, help="Publish sensor_ready.json and wait here for response.json")
    parser.add_argument("--response-timeout", type=float, default=600.)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--camera-view", choices=("head", "overview"), default="head",
                        help="Head uses the real d435_link with explicitly approximate camera extrinsics")
    parser.add_argument("--camera", help="Override with one existing /World/... camera prim")
    parser.add_argument("--renderer", choices=("RaytracedLighting", "RealTimePathTracing"), default="RealTimePathTracing")
    parser.add_argument("--anti-aliasing", type=int, choices=(0, 1, 2, 3, 4), default=4,
                        help="Isaac RTX mode: 0 off, 1 TAA, 2 FXAA, 3 DLSS, 4 DLAA")
    parser.add_argument("--max-bounces", type=int, default=3)
    parser.add_argument("--render-warmup", type=int, default=4,
                        help="Discarded fresh render captures, all guarded against physics advancement")
    parser.add_argument("--physics-steps", type=int, default=2, help="Recorded settling ticks before the first frame")
    parser.add_argument("--history-frames", type=int, choices=(1, 2), default=1,
                        help="One current frame, or two frames separated by real physics ticks")
    parser.add_argument("--history-interval", type=float, default=20 / 30,
                        help="Seconds between two real frames, rounded to configured physics ticks (default 2/3)")
    parser.add_argument("--home", action="store_true", help="Use the larger furnished scene")
    parser.add_argument("--validate-only", action="store_true", help="Validate without importing or starting Isaac")
    args = parser.parse_args(argv)
    if min(args.gpu, args.max_bounces, args.physics_steps, args.render_warmup) < 0:
        parser.error("GPU index, bounces, physics steps and render warmup must be nonnegative")
    if min(args.width, args.height) < 1:
        parser.error("Camera dimensions must be positive")
    if not all(math.isfinite(value) and value > 0 for value in (args.history_interval, args.response_timeout)):
        parser.error("History interval and response timeout must be finite and positive")
    if args.camera and (not args.camera.startswith("/World/") or args.camera.endswith("/")):
        parser.error("--camera must be an existing /World/... camera prim")
    return args


def preflight(args):
    # No task imports, simulator imports, or writes to task packages during preflight.
    if str(REPOSITORY) not in sys.path:
        sys.path.insert(0, str(REPOSITORY))
    from persona_bridge.catalog import load_task
    from persona_bridge.runtime import load_compiled_instruction
    from scripts.background_paths import scene_path

    task = load_task(args.task)
    task_root = REPOSITORY / "tasks" / task.folder
    config = json.loads((task_root / "config/task.json").read_text())
    compiled = load_compiled_instruction(args.instruction_file, task_id=args.task, folder=task.folder,
                                         persona=args.persona, config_instruction=config["instruction"])
    scene = scene_path(task_root, home=args.home, scene_name=config.get("scene_name", task.folder))
    # Task 1's original standalone runner explicitly uses 120 Hz.
    dt = float(config.get("physics_dt", 1 / 120))
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Task physics_dt must be finite and positive")
    interval_steps = max(1, int(math.floor(args.history_interval / dt + .5)))
    output = args.output.expanduser().resolve()
    exchange = args.exchange_dir.expanduser().resolve() if args.exchange_dir else None
    reserved = [output / name for name in ("metadata.json", "observation.npz", "probe_report.json")]
    if exchange is not None:
        reserved.append(exchange / "sensor_ready.json")
    existing = [str(path) for path in reserved if path.exists()]
    if existing:
        raise ValueError("Choose a fresh output/exchange directory; existing artifacts: " + ", ".join(existing))
    return task_root, config, compiled, scene, dt, interval_steps, output, exchange


class CameraCapture:
    """One real RGB render product, with physics and render-freshness guards."""

    def __init__(self, stage, path, resolution):
        import omni.replicator.core as rep
        from pxr import UsdGeom

        if not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera):
            raise ValueError("No USD camera at " + path)
        rep.orchestrator.set_capture_on_play(False)
        self.product = rep.create.render_product(path, resolution)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach(self.product)
        self.resolution = resolution

    def capture(self, manager, episode_step, dt):
        import carb.settings
        import numpy as np
        import omni.graph.core as og
        import omni.replicator.core as rep

        dispatcher_path = "/Render/PostProcess/SDGPipeline/PostProcessDispatcher"
        dispatcher = og.get_node_by_path(dispatcher_path)
        before_compute = dispatcher.get_compute_count() if dispatcher else 0
        before_steps = int(manager.get_num_physics_steps())
        before_time = float(manager.get_simulation_time())
        settings = carb.settings.get_settings()
        key = "/app/player/playSimulations"
        previous = settings.get_as_bool(key)
        try:
            settings.set_bool(key, False)
            rep.orchestrator.step(delta_time=0., rt_subframes=1, pause_timeline=False, wait_for_render=True)
        finally:
            settings.set_bool(key, previous)
        after_steps = int(manager.get_num_physics_steps())
        after_time = float(manager.get_simulation_time())
        dispatcher = og.get_node_by_path(dispatcher_path)
        after_compute = dispatcher.get_compute_count() if dispatcher else 0
        if after_steps != before_steps or abs(after_time - before_time) > 1e-9:
            raise RuntimeError("RGB capture advanced physics; refusing an unrecorded sensor sample")
        if after_compute <= before_compute:
            raise RuntimeError("RGB capture did not evaluate a fresh render graph")
        frame = np.asarray(self.annotator.get_data())
        if (frame.ndim != 3 or frame.shape[:2] != (self.resolution[1], self.resolution[0])
                or frame.shape[2] < 3 or frame.dtype != np.uint8):
            raise RuntimeError("RGB annotator returned an empty or unexpected image: " + str(frame.shape))
        return frame[..., :3].copy(), {
            "episode_physics_step": episode_step, "time_s": episode_step * dt,
            "simulation_time_s": after_time, "simulation_physics_step": after_steps,
            "capture_source": "fresh_replicator_graph", "dispatcher_compute_before": before_compute,
            "dispatcher_compute_after": after_compute, "physics_steps_added_by_capture": after_steps - before_steps,
        }

    def close(self):
        self.annotator.detach()
        self.product.destroy()


def as_array(value):
    import numpy as np

    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


def robot_sample(robot, links, meters_per_unit):
    import numpy as np

    positions, orientations = links.get_world_poses()
    result = {
        "joint_positions_rad": as_array(robot.get_dof_positions())[0].astype(np.float32).copy(),
        "joint_velocities_rad_s": as_array(robot.get_dof_velocities())[0].astype(np.float32).copy(),
        "link_positions_m": as_array(positions).astype(np.float32).copy() * meters_per_unit,
        "link_orientations_wxyz": as_array(orientations).astype(np.float32).copy(),
    }
    if any(not np.isfinite(value).all() for value in result.values()):
        raise RuntimeError("Simulator produced nonfinite measured robot state")
    return result


def camera_world_transform(stage, camera_path, link_paths, sample, meters_per_unit):
    """Combine fixed USD camera extrinsics with its measured native link pose."""
    from pxr import Gf, UsdGeom

    cache = UsdGeom.XformCache()
    camera_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(camera_path))
    ancestors = [path for path in link_paths if camera_path.startswith(path + "/")]
    if not ancestors:
        return camera_world, None
    parent = max(ancestors, key=len)
    index = link_paths.index(parent)
    position = sample["link_positions_m"][index] / meters_per_unit
    rotation = sample["link_orientations_wxyz"][index]
    live_parent = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(float(rotation[0]),
                                                Gf.Vec3d(*map(float, rotation[1:])))),
                             Gf.Vec3d(*map(float, position)))
    authored_parent = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))
    return camera_world * authored_parent.GetInverse() * live_parent, parent


def configure_camera(stage, args, config, link_paths, sample, meters_per_unit):
    """Create a head-attached probe camera only in the stage's session layer."""
    from pxr import Gf, UsdGeom

    if args.camera or args.camera_view == "overview":
        path = args.camera or "/World/Cameras/Overview"
        return {"prim_path": path, "view": "custom_existing" if args.camera else "external_overview",
                "view_note": "Existing task camera; an external view is not a G1 ego camera."}
    anchor_path = "/World/Robot/torso_link/d435_link"
    anchor = stage.GetPrimAtPath(anchor_path)
    if not anchor.IsValid():
        raise ValueError("Cannot locate the bundled G1 d435_link; use --camera-view overview or --camera explicitly")
    anchor_world, native_parent = camera_world_transform(stage, anchor_path, link_paths, sample, meters_per_unit)
    if native_parent is None:
        raise ValueError("Head camera anchor has no measured native robot link ancestor")
    target = Gf.Vec3d(*map(float, config["preview_camera"]["target"]))
    eye = anchor_world.ExtractTranslation()
    direction = target - eye
    if direction.GetLength() < 1e-6:
        raise ValueError("Head camera anchor coincides with the configured workspace viewing target")
    # A small documented offset avoids starting the optical ray inside the head
    # mesh. This is a probe calibration, not the model's training calibration.
    eye += direction.GetNormalized() * (.025 / meters_per_unit)
    world = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
    local = world * anchor_world.GetInverse()
    path = anchor_path + "/PersonaInferenceProbeCamera"
    camera = UsdGeom.Camera.Define(stage, path)
    camera.AddTransformOp().Set(local)
    camera.CreateFocalLengthAttr(18.)
    camera.CreateHorizontalApertureAttr(24.)
    camera.CreateVerticalApertureAttr(24. * args.height / args.width)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.03 / meters_per_unit, 100. / meters_per_unit))
    return {"prim_path": path, "view": "head_approximate", "anchor_prim": anchor_path,
            "native_link": native_parent, "mount_offset_toward_target_m": .025,
            "initial_aim_target_stage_units": list(target),
            "local_transform_row_major": [list(row) for row in local],
            "view_note": "Attached to the real G1 d435_link, with approximate extrinsics aimed at the configured workspace; not a calibrated match to the model's training camera."}


def run(args, inputs):
    task_root, config, compiled, scene, dt, interval_steps, output, exchange = inputs
    output.mkdir(parents=True, exist_ok=True)
    request_id = uuid.uuid4().hex
    report = {"schema_version": "1.0", "request_id": request_id, "status": "starting", "scope": SCOPE,
              "command_argv": [sys.executable, *sys.argv],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "task": {"id": args.task, "folder": task_root.name}, "gpu_snapshots": []}
    report_path = output / "probe_report.json"

    def snapshot(phase):
        report["gpu_snapshots"].append(gpu_snapshot(phase, args.gpu))
        atomic_json(report_path, report)

    app = camera = None
    exit_code = 1
    app_config = {
        "headless": True, "hide_ui": True, "disable_viewport_updates": True,
        "width": args.width, "height": args.height, "window_width": args.width, "window_height": args.height,
        "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False, "max_gpu_count": 1,
        "renderer": args.renderer, "max_bounces": args.max_bounces,
        "max_specular_transmission_bounces": 1, "max_volume_bounces": 0,
        "samples_per_pixel_per_frame": 1, "anti_aliasing": args.anti_aliasing, "denoiser": False,
        "sync_loads": True,
    }
    report["simulation_app_config"] = app_config
    try:
        snapshot("before_simulation_app")
        # Simulator-dependent imports must follow SimulationApp construction.
        from isaacsim import SimulationApp

        app = SimulationApp(app_config)
        snapshot("after_simulation_app")
        import carb.settings
        import numpy as np
        import omni.timeline
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.version import get_version

        report["runtime"] = {"isaacsim_version": list(get_version()), "python_version": sys.version}

        timeline = omni.timeline.get_timeline_interface()
        timeline.pause()
        context = omni.usd.get_context()
        if not context.open_stage(str(scene)):
            raise RuntimeError("Could not open task scene " + str(scene))
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        for _ in range(4):
            app.update()
        robot_prim = stage.GetPrimAtPath("/World/Robot")
        if not robot_prim.IsValid():
            raise RuntimeError("Task scene contains no /World/Robot")
        authored_joints = [str(prim.GetPath()) for prim in Usd.PrimRange(robot_prim)
                           if prim.IsA(UsdPhysics.RevoluteJoint)]
        if len(authored_joints) != 43:
            raise RuntimeError(f"Expected the bundled 43-DOF G1; found {len(authored_joints)} revolute joints")
        sys.path.insert(0, str(task_root))
        task_module = importlib.import_module("isaac_task")
        task_class = task_module.SharedDeskTask if args.task == 1 else task_module.PersonalizedTask
        task = task_class(args.persona)
        SimulationManager.setup_simulation(dt=dt, device="cpu")
        actual_dt = float(SimulationManager.get_physics_dt())
        if abs(actual_dt - dt) > 1e-9:
            raise RuntimeError("Simulator physics_dt does not match the task configuration")
        timeline.play()
        # Process the play event to initialize articulation tensor views. All
        # initialization ticks are accounted separately from the reset episode.
        app.update()
        SimulationManager.step()
        task.reset()
        reset_steps = int(SimulationManager.get_num_physics_steps())
        reset_time = float(SimulationManager.get_simulation_time())
        names = list(task.robot.dof_names)
        if len(names) != 43 or len(set(names)) != len(names):
            raise RuntimeError("Live G1 articulation did not expose 43 distinct joint names")
        link_paths = list(task.robot.link_paths[0])
        links = getattr(task, "robot_links", None)
        if links is None:
            links = RigidPrim(link_paths, reset_xform_op_properties=False)
        meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
        hold = as_array(task.robot.get_dof_positions())[0].copy()
        task.apply_joint_targets(dict(zip(names, hold.tolist())))
        record_step = getattr(task, "record_step", None)
        before_step = getattr(task, "before_step", None)
        if record_step is not None:
            record_step(0.)
        camera_info = configure_camera(stage, args, config, link_paths,
                                       robot_sample(task.robot, links, meters_per_unit), meters_per_unit)
        camera = CameraCapture(stage, camera_info["prim_path"], (args.width, args.height))
        settings = carb.settings.get_settings()
        # Opening a stage or creating a render product can restore RTX defaults.
        # Reapply after both, then retain actual settings rather than only intent.
        app.reset_render_settings()
        settings.set("/rtx/rendermode", args.renderer)
        if args.anti_aliasing not in (3, 4):
            settings.set_bool("/rtx-transient/post/aa/limitedOps", False)
        settings.set_int("/rtx/post/aa/op", args.anti_aliasing)
        settings.set_bool("/rtx-transient/dlssg/enabled", False)
        settings.set_bool("/rtx/hydra/supportMultiTickRate", True)
        report["scene"] = {
            "path": str(scene), "sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
            "furnished": args.home, "robot_prim": "/World/Robot", "revolute_joint_count": len(authored_joints),
            "live_dof_count": len(names), "native_link_count": len(link_paths), "meters_per_unit": meters_per_unit,
            "base_anchor_active": bool(stage.GetPrimAtPath("/World/Robot/TaskBaseAnchor").IsActive()),
            "requested_render_products": 1, "renderer": settings.get("/rtx/rendermode"),
        }
        snapshot("after_scene_and_robot_initialization")
        print(json.dumps({"event": "scene_ready", **report["scene"]}), flush=True)
        frames, samples, frame_metadata, warmup_metadata = [], [], [], []
        episode_step = 0
        frame_steps = [args.physics_steps] + [interval_steps] * (args.history_frames - 1)
        for frame_index, count in enumerate(frame_steps):
            for _ in range(count):
                if before_step is not None:
                    before_step(dt)
                SimulationManager.step(update_fabric=SimulationManager.is_fabric_enabled())
                episode_step += 1
                if record_step is not None:
                    record_step(dt)
            if int(SimulationManager.get_num_physics_steps()) - reset_steps != episode_step:
                raise RuntimeError("Simulator physics count differs from recorded episode ticks")
            if frame_index == 0:
                for _ in range(args.render_warmup):
                    warmup_frame, warmup_info = camera.capture(SimulationManager, episode_step, dt)
                    warmup_info["rgb_mean"] = float(warmup_frame.mean())
                    warmup_metadata.append(warmup_info)
            frame, frame_info = camera.capture(SimulationManager, episode_step, dt)
            frame_info["frame_index"] = frame_index
            frame_info["rgb_mean"] = float(frame.mean())
            frame_info["rgb_std"] = float(frame.std())
            frame_info["near_black_pixel_fraction"] = float(np.mean(np.max(frame, axis=-1) < 5))
            sample = robot_sample(task.robot, links, meters_per_unit)
            camera_world, camera_parent = camera_world_transform(stage, camera_info["prim_path"], link_paths, sample, meters_per_unit)
            camera_rotation = camera_world.ExtractRotationQuat()
            frame_info["camera_world_position_m"] = [float(value) * meters_per_unit for value in camera_world.ExtractTranslation()]
            frame_info["camera_world_orientation_wxyz"] = [camera_rotation.GetReal(), *camera_rotation.GetImaginary()]
            frame_info["camera_native_link"] = camera_parent
            frames.append(frame)
            samples.append(sample)
            frame_metadata.append(frame_info)
            print(json.dumps({"event": "sensor_frame", **frame_info, "rgb_shape": list(frame.shape)}), flush=True)
        render_keys = ("/rtx/rendermode", "/rtx/post/aa/op", "/rtx/rtpt/maxBounces",
                       "/rtx/pathtracing/maxBounces", "/rtx-transient/dlssg/enabled",
                       "/rtx/hydra/supportMultiTickRate")
        report["scene"]["render_settings_at_capture"] = {key: settings.get(key) for key in render_keys}
        timeline.pause()
        # No app updates, renders, or physics ticks while the model owns the GPU.
        settings.set_bool("/app/player/playSimulations", False)
        arrays = {key: np.stack([sample[key] for sample in samples]) for key in samples[0]}
        arrays.update(rgb=frames[-1], rgb_history=np.stack(frames), joint_names=np.asarray(names),
                      link_paths=np.asarray(link_paths), time_s=np.asarray([item["time_s"] for item in frame_metadata]),
                      simulation_time_s=np.asarray([item["simulation_time_s"] for item in frame_metadata]))
        npz_path = output / "observation.npz"
        with tempfile.NamedTemporaryFile(dir=output, prefix=".observation", suffix=".npz", delete=False) as stream:
            temporary_npz = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        temporary_npz.replace(npz_path)
        preview_paths = []
        try:
            from PIL import Image

            for index, frame in enumerate(frames):
                preview = output / f"rgb_{index:03d}.png"
                Image.fromarray(frame).save(preview)
                preview_paths.append(str(preview))
        except ImportError:
            pass
        current = samples[-1]
        metadata = {
            "schema_version": "1.0", "request_id": request_id, "scope": SCOPE,
            "task": report["task"], "instruction": compiled.instruction, "raw_instruction": compiled.raw_instruction,
            "instruction_sha256": compiled.sha256, "compiled_instruction": compiled.payload,
            "persona_bridge": compiled.report(), "camera_path": camera_info["prim_path"], "camera_view": camera_info["view"],
            "camera": {**camera_info, "width": args.width, "height": args.height,
                       "frame_metadata": frame_metadata, "preview_paths": preview_paths,
                       "discarded_warmup_captures": warmup_metadata},
            "physics": {"configured_dt_s": dt, "actual_dt_s": actual_dt, "physics_hz": 1 / actual_dt,
                        "dt_source": "config/task.json" if "physics_dt" in config else "Task 1 standalone runner default",
                        "initialization_physics_steps": reset_steps, "initialization_simulation_time_s": reset_time,
                        "episode_physics_steps": episode_step, "settling_physics_steps": args.physics_steps,
                        "history_interval_requested_s": args.history_interval,
                        "history_interval_physics_steps": interval_steps, "history_interval_actual_s": interval_steps * actual_dt,
                        "sample_rate_hz": 1 / (interval_steps * actual_dt) if args.history_frames > 1 else None,
                        "frames": args.history_frames,
                        "physics_steps_added_by_capture": sum(item["physics_steps_added_by_capture"] for item in frame_metadata)},
            "robot": {"source": "Isaac Sim live Articulation and native RigidPrim tensor views",
                      "joint_names": names, "joint_positions_rad": current["joint_positions_rad"].tolist(),
                      "joint_velocities_rad_s": current["joint_velocities_rad_s"].tolist(),
                      "joint_positions_by_name_rad": dict(zip(names, current["joint_positions_rad"].tolist())),
                      "links_world": {path: {"position_m": position.tolist(), "orientation_wxyz": rotation.tolist()}
                                      for path, position, rotation in zip(link_paths, current["link_positions_m"], current["link_orientations_wxyz"])},
                      "hold_target_rad": hold.tolist(), "missing_values_imputed": False},
            "npz_arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()},
            "scene": report["scene"], "runtime": report["runtime"], "simulation_app_config": app_config,
            "action_execution": "Only joint targets measured immediately after reset are held; model output is never executed.",
            "evaluation": "Not scored. Neither inference completion nor holding joints demonstrates task success.",
        }
        metadata_path = output / "metadata.json"
        atomic_json(metadata_path, metadata)
        report.update(status="sensors_captured", observation_npz=str(npz_path), metadata_json=str(metadata_path))
        snapshot("after_sensor_capture")
        if exchange is not None:
            response_path = exchange / "response.json"
            request = {"schema_version": "1.0", "request_id": request_id, "status": "ready",
                       "observation_npz": str(npz_path), "metadata_json": str(metadata_path),
                       "instruction": compiled.instruction, "response_path": str(response_path),
                       "simulator_pid": os.getpid(), "simulator_loaded": True,
                       "scope": SCOPE}
            atomic_json(exchange / "sensor_ready.json", request)
            print(json.dumps({"event": "waiting_for_inference", **request}), flush=True)
            started = time.monotonic()
            heartbeat = started
            before_wait = (int(SimulationManager.get_num_physics_steps()), float(SimulationManager.get_simulation_time()))
            while True:
                response = read_response(response_path, request_id)
                if response is not None:
                    report["inference_response"] = response
                    report["status"] = "inference_returned" if response["status"] in ("ok", "success") else "inference_failed"
                    break
                elapsed = time.monotonic() - started
                if elapsed >= args.response_timeout:
                    raise TimeoutError(f"No response for request {request_id} after {elapsed:.1f}s; expected {response_path}")
                if time.monotonic() - heartbeat >= 30:
                    snapshot("waiting_for_inference")
                    heartbeat = time.monotonic()
                time.sleep(.25)
            after_wait = (int(SimulationManager.get_num_physics_steps()), float(SimulationManager.get_simulation_time()))
            if after_wait != before_wait:
                raise RuntimeError("Physics advanced while waiting for model inference")
            report["inference_wait_s"] = time.monotonic() - started
            report["simulator_resident_during_inference"] = True
            snapshot("after_inference_response")
        print(json.dumps({"event": "probe_result", "status": report["status"], "scope": SCOPE,
                          "report": str(report_path)}), flush=True)
        exit_code = 0 if report["status"] != "inference_failed" else 1
        return exit_code
    except BaseException as exc:
        import traceback

        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        snapshot("failure")
        traceback.print_exc()
        raise
    finally:
        try:
            if camera is not None:
                camera.close()
        finally:
            if app is not None:
                # Isaac's fast shutdown terminates the process, so publish the
                # final evidence first and preserve a failed inference exit code.
                snapshot("before_simulation_app_close")
                import inspect

                if "exit_code" in inspect.signature(app.close).parameters:
                    app.close(exit_code=exit_code)
                elif exit_code:
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(exit_code)
                else:
                    app.close()
            snapshot("after_simulation_app_close")


def main(argv=None):
    sys.dont_write_bytecode = True
    args = parse_args(argv)
    inputs = preflight(args)
    if args.validate_only:
        root, _, compiled, scene, dt, interval_steps, output, exchange = inputs
        print(json.dumps({"status": "validated", "task": {"id": args.task, "folder": root.name},
                          "scene": str(scene), "instruction_sha256": compiled.sha256,
                          "physics_dt": dt, "history_interval_steps": interval_steps,
                          "output": str(output), "exchange_dir": str(exchange) if exchange else None,
                          "scope": "CPU preflight only; Isaac and model inference have not run."}, indent=2))
        return 0
    return run(args, inputs)


if __name__ == "__main__":
    raise SystemExit(main())
