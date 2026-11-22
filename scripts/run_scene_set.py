"""Explore and run native persona tasks inside one shared cafe in Isaac Sim 6.

Station changes start a new episode and reset the fixed G1 mount. They are not
navigation. Public policies receive RGB, measured joints and compiled text only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "scene_sets/cafe/config.json")
    parser.add_argument("--station", help="Station id or original task number; defaults to coffee, or the first station in a selected set")
    parser.add_argument("--task-set", help="Named subset from the cafe manifest")
    parser.add_argument("--persona", choices=("A", "B"), default="A")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, help="Physics ticks per episode; headless default: 240")
    parser.add_argument("--check-all", action="store_true", help="Run every selected station as a fresh episode")
    parser.add_argument("--motion-check", action="store_true", help="Small scripted shoulder movement; not a task-solving policy")
    parser.add_argument("--capture", type=Path, help="Save real overview, interior, station and robot-camera previews here")
    parser.add_argument("--report", type=Path, help="Save measured physics, actions and native scores")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--renderer", choices=("RaytracedLighting", "RealTimePathTracing"), default="RealTimePathTracing")
    parser.add_argument("--policy", help="Public policy module:factory; see docs/persona_policy_interface.md")
    parser.add_argument("--instruction-file", type=Path, help="Compiled MatrAIx/persona input for a single station")
    parser.add_argument("--policy-interval", type=int, default=1,
                        help="Physics ticks between fresh RGB frames; policy.step still runs every physics tick. "
                             "Use 4 for a 30 Hz camera or 12 for 10 Hz only when the policy's sample period matches")
    parser.add_argument("--camera", choices=("head", "station"), default="head", help="RGB supplied to the policy, at 640 x 480")
    parser.add_argument("--validate-only", action="store_true", help="CPU manifest and instruction checks; no simulator")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.policy_interval) < 1 or (args.steps is not None and args.steps < 1):
        parser.error("Dimensions, policy interval and steps must be positive")
    if args.policy and (args.policy.count(":") != 1 or not all(args.policy.split(":"))):
        parser.error("--policy must be module:factory")
    if args.policy and args.motion_check:
        parser.error("Choose a policy or the scripted motion check")
    if args.instruction_file and args.check_all:
        parser.error("A compiled instruction binds one station; omit --check-all")
    if args.headless or args.check_all:
        args.steps = args.steps or 240
    if args.capture and args.steps is None:
        args.steps = 240
    return args


def preflight(args):
    from scene_sets.runtime import NativeStation
    config = json.loads(args.config.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported scene-set manifest version")
    stations = config["stations"]
    if not isinstance(stations, list) or not stations:
        raise ValueError("Scene set requires a nonempty stations list")
    if len({s["id"] for s in stations}) != len(stations):
        raise ValueError("Duplicate station IDs")
    if len({s["prim_path"] for s in stations}) != len(stations):
        raise ValueError("Stations must use distinct prim paths")
    groups = config.get("task_sets", [])
    if len({group["id"] for group in groups}) != len(groups):
        raise ValueError("Duplicate task-set IDs")
    available = {s["id"] for s in stations}
    for group in groups:
        members = group["stations"]
        if (not isinstance(members, list) or not members or len(set(members)) != len(members)
                or set(members) - available):
            raise ValueError("Task set must contain distinct known station IDs: " + group["id"])
    if args.task_set:
        group = next((g for g in groups if g["id"] == args.task_set), None)
        if group is None:
            raise ValueError("Unknown task set: " + args.task_set)
        ids = group["stations"]
        stations = [next(s for s in stations if s["id"] == sid) for sid in ids]
    if args.station is None:
        selected = stations[0] if args.task_set else next((s for s in stations if s["id"] == "coffee"), stations[0])
    else:
        selected = next((s for s in stations if args.station in (s["id"], str(s["task_id"]))), None)
        if selected is None:
            raise ValueError("Station is not part of the selected set: " + args.station)
    for station in stations:
        native = NativeStation(station)
        native.compiled_instruction(args.persona, args.instruction_file if station is selected else None)
        if not (ROOT / station["source_scene"]).is_file():
            raise ValueError("Missing source scene: " + station["source_scene"])
    if not (ROOT / config["scene"]).is_file():
        raise ValueError("Build the cafe first: bash scripts/usd_python.sh scene_sets/cafe/build.py")
    return config, stations, selected


def place_robot(stage, native, robot_path):
    """Episode setup only: move both the USD root and its world fixed joint."""
    from pxr import Gf, UsdGeom, UsdPhysics
    mount = native.config["robot_mount"]
    position = native.frame.to_world_position(mount["position"])
    orientation = native.frame.to_world_orientation(mount["orientation_wxyz"])
    rotation = Gf.Quatd(orientation[0], Gf.Vec3d(*orientation[1:]))
    xform = UsdGeom.Xformable(stage.GetPrimAtPath(robot_path))
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(Gf.Matrix4d(Gf.Rotation(rotation), Gf.Vec3d(*position)))
    anchor = UsdPhysics.FixedJoint(stage.GetPrimAtPath(robot_path + "/TaskBaseAnchor"))
    if not anchor:
        raise ValueError("Shared robot must have a fixed TaskBaseAnchor")
    anchor.GetLocalPos0Attr().Set(Gf.Vec3f(*position))
    anchor.GetLocalRot0Attr().Set(Gf.Quatf(orientation[0], Gf.Vec3f(*orientation[1:])))
    return {"position_m": position, "orientation_wxyz": orientation, "mode": "episode_reset_fixed_mount"}


def bounded_joint_target(value, lower, upper):
    """Keep a manual command within the articulation's measured radian limits."""
    if not all(math.isfinite(v) for v in (value, lower, upper)) or lower > upper:
        raise ValueError("Manual joint control requires a finite target and valid joint limits")
    return min(upper, max(lower, value))


def capture_ready(camera, manager, step, dt):
    """New render products may need several graph ticks before RGB exists.

    Only empty startup buffers are retried. Freshness/physics guard failures
    propagate immediately, and no empty image can reach a policy or preview.
    """
    for attempt in range(12):
        try:
            return camera.capture(manager, step, dt)
        except RuntimeError as exc:
            if "RGB annotator returned an empty or unexpected image: (0,)" not in str(exc) or attempt == 11:
                raise


def set_presentation_view(stage, view):
    """Open the roof for external cutaways; its physical collider stays active."""
    from pxr import UsdGeom
    ceiling = stage.GetPrimAtPath("/World/Architecture/Ceiling")
    if ceiling:
        visible = view.lower().rsplit("/", 1)[-1] not in ("overview", "topdown")
        UsdGeom.Imageable(ceiling).GetVisibilityAttr().Set("inherited" if visible else "invisible")


def build_joint_controls(frame, task, requests, enabled):
    """Rebuild the manual panel from this episode's real articulation DOFs."""
    import omni.ui as ui
    from scripts.probe_task_inference import as_array

    names = list(task.robot.dof_names)
    lower, upper = task.robot.get_dof_limits()
    lower, upper = as_array(lower)[0].tolist(), as_array(upper)[0].tolist()
    first = names.index("left_shoulder_roll_joint") if "left_shoulder_roll_joint" in names else 0
    frame.clear()
    with frame:
        with ui.VStack(spacing=5):
            ui.Label("Manual joint control (radians)", height=20)
            selector = ui.ComboBox(first, *names, enabled=enabled, height=24)
            with ui.HStack(height=26):
                value = ui.FloatDrag(step=.01, precision=3, enabled=enabled)
                def queue_target():
                    index = selector.model.get_item_value_model().as_int
                    try:
                        target = bounded_joint_target(value.model.as_float, lower[index], upper[index])
                    except ValueError as exc:
                        detail.text = str(exc)
                        return
                    value.model.set_value(target)
                    requests["joint_targets"] = {names[index]: target}
                    detail.text = f"Queued {target:.3f} rad; applied on the next playing tick."
                apply = ui.Button("Apply target", clicked_fn=queue_target, enabled=enabled, width=115)
            detail = ui.Label("", word_wrap=True, height=32)

            def refresh_target(*unused):
                index = selector.model.get_item_value_model().as_int
                lo, hi = lower[index], upper[index]
                valid = math.isfinite(lo) and math.isfinite(hi) and lo <= hi
                value.enabled = apply.enabled = enabled and valid
                if valid:
                    value.min, value.max = lo, hi
                    measured = float(as_array(task.robot.get_dof_positions())[0, index])
                    value.model.set_value(bounded_joint_target(measured, lo, hi))
                    detail.text = (f"Joint limits: {lo:.3f} to {hi:.3f} rad." if enabled
                                   else "Manual input is disabled while a policy or motion check owns the robot.")
                else:
                    detail.text = "This joint has no finite authored limits; manual input is disabled."
            selector.model.add_item_changed_fn(refresh_target)
            refresh_target()


def run(args, inputs):
    config, stations, selected = inputs
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless, "width": 1280, "height": 800,
                         "renderer": args.renderer, "anti_aliasing": 4,
                         "samples_per_pixel_per_frame": 2, "max_bounces": 4,
                         "multi_gpu": False, "active_gpu": 0, "physics_gpu": 0,
                         "display_options": 1024, "fast_shutdown": True})
    report = {"schema_version": 1, "scene_set": config["id"], "scene": config["scene"],
              "scope": "Shared interactive scene; each station is an independently reset native task episode.",
              "navigation": "not_implemented", "policy": args.policy, "episodes": []}
    report["created_utc"] = datetime.now(timezone.utc).isoformat()
    report["source_sha256"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (ROOT / config["scene"], Path(__file__).resolve(), ROOT / "scene_sets/runtime.py", ROOT / "scene_sets/cafe/config.json")}
    task = policy_camera = None
    exit_code = 1
    try:
        import carb.settings
        import numpy as np
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.core.simulation_manager import SimulationManager as manager
        from isaacsim.core.version import get_version
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import Usd, UsdGeom, UsdPhysics
        from scene_sets.runtime import NativeStation, SceneSetTask
        from scripts.persona_task_runner import render_without_physics
        from scripts.probe_task_inference import CameraCapture, configure_camera, robot_sample, as_array

        report["isaac_sim_version"] = list(get_version())
        settings = carb.settings.get_settings()
        settings.set_bool("/app/player/playSimulations", False)
        settings.set_bool("/rtx/hydra/supportMultiTickRate", True)
        settings.set_bool("/rtx-transient/dlssg/enabled", False)
        timeline = omni.timeline.get_timeline_interface()
        context = omni.usd.get_context()
        requests = {"station": selected, "persona": args.persona, "restart": False, "camera": "station",
                    "evaluate": False, "joint_targets": None}
        ui_refs = {}
        if not args.headless:
            import omni.ui as ui
            window = ui.Window("Persona Cafe | task episodes", width=420, height=520)
            ui_refs["window"] = window
            with window.frame:
                with ui.VStack(spacing=8):
                    ui.Label("ONE CAFE / SIX PERSONA TASKS", height=24)
                    ui.Label("Choose a station, then start a new episode.", height=20)
                    station_box = ui.ComboBox(stations.index(selected), *[f"Task {s['task_id']} - {s['id']}" for s in stations],
                                              enabled=args.instruction_file is None)
                    persona_box = ui.ComboBox(0 if args.persona == "A" else 1, "Persona A", "Persona B",
                                              enabled=args.instruction_file is None)
                    def reset_selection():
                        requests.update(station=stations[station_box.model.get_item_value_model().as_int],
                                        persona=("A", "B")[persona_box.model.get_item_value_model().as_int], restart=True)
                    ui.Button("Start / reset selected task", clicked_fn=reset_selection, height=30)
                    with ui.HStack(height=28):
                        for label, camera in (("Station", "station"), ("Room", "overview"), ("Interior", "interior"), ("Robot", "head")):
                            ui.Button(label, clicked_fn=lambda c=camera: requests.update(camera=c))
                    ui_refs["instruction"] = ui.Label("", word_wrap=True, height=105)
                    ui_refs["score"] = ui.Label("", word_wrap=True, height=40)
                    ui.Button("Evaluate current state", clicked_fn=lambda: requests.update(evaluate=True), height=28)
                    ui_refs["joint_panel"] = ui.Frame(height=117)
                    ui.Label("Switching resets the scene and robot at the selected station.", word_wrap=True, height=32)

        queue = list(stations) if args.check_all else [selected]
        while app.is_running() and queue:
            station = queue.pop(0)
            persona = requests["persona"]
            timeline.stop()
            if policy_camera:
                policy_camera.close()
                policy_camera = None
            if task:
                task.close()
                task = None
            # Reopening restores every station, including inactive props, and
            # prevents stale tensor handles after a fixed-base relocation.
            context.close_stage()
            app.update()
            if not context.open_stage(str(ROOT / config["scene"])):
                raise RuntimeError("Could not open the cafe stage")
            stage = context.get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
            if stage.GetCompositionErrors():
                raise RuntimeError(str(stage.GetCompositionErrors()))
            native = NativeStation(station)
            mount = place_robot(stage, native, config["robot_prim"])
            compiled = native.compiled_instruction(persona, args.instruction_file)
            for _ in range(4):
                app.update()
            roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
            physics_scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
            if len(roots) != 1 or len(physics_scenes) != 1:
                raise RuntimeError(f"Expected one G1 and one physics scene, got {len(roots)}, {len(physics_scenes)}")
            task = SceneSetTask(station, persona, robot_prim=config["robot_prim"], compiled=compiled)
            manager.setup_simulation(dt=task.dt, device="cpu")
            # Isaac's initial play/update must parse PhysX and create tensor
            # views. Disable automatic stepping only after that startup event.
            settings.set_bool("/app/player/playSimulations", True)
            timeline.play()
            app.update()
            manager.step()
            if not task.robot.is_physics_tensor_entity_valid():
                raise RuntimeError("G1 physics tensors did not initialize after the play event")
            task.reset()
            settings.set_bool("/app/player/playSimulations", False)
            requests["joint_targets"] = None
            requests["joint_targets"] = None
            baseline = int(manager.get_num_physics_steps())
            initial_robot = task.observations()["robot"]
            expected = native.initial_world_state()
            actual = task.object_state(world=True)
            reset_error = max(np.linalg.norm(np.asarray(actual[n]["position"]) - expected[n]["position"]) for n in expected)
            if reset_error > 1e-4 or len(task.robot.dof_names) != 43:
                raise RuntimeError("Shared robot DOF or station reset verification failed")
            link_paths = list(task.robot.link_paths[0])
            links = RigidPrim(link_paths, reset_xform_op_properties=False)
            # Observe every station's movable objects, including inactive ones:
            # added cafe furniture must not knock neighbouring task props away.
            room_objects = []
            for neighbour in config["stations"]:
                binding = NativeStation(neighbour)
                for name, pose in binding.initial_world_state().items():
                    if binding.config["objects"][name]["movable"]:
                        room_objects.append((neighbour["id"], name, binding.object_prim_path(name), pose["position"]))
            room_view = RigidPrim([item[2] for item in room_objects], reset_xform_op_properties=False)
            head_intrinsics = config["head_camera"]
            head_resolution = tuple(head_intrinsics["resolution_px"])
            camera_args = argparse.Namespace(camera=None, camera_view="head",
                                             width=head_resolution[0], height=head_resolution[1])
            camera_config = dict(native.config)
            camera_config["preview_camera"] = dict(native.config["preview_camera"])
            camera_config["preview_camera"]["target"] = native.frame.to_world_position(native.config["preview_camera"]["target"])
            head = configure_camera(stage, camera_args, camera_config, link_paths,
                                    robot_sample(task.robot, links, 1.), 1.)
            # The generic probe's narrower lens excludes the edge props on the
            # tray and dining stations. This cafe-only lens keeps the authored
            # workspaces in frame, without changing any native task camera.
            head_camera = UsdGeom.Camera(stage.GetPrimAtPath(head["prim_path"]))
            focal = head_intrinsics["focal_length_mm"]
            horizontal = head_intrinsics["horizontal_aperture_mm"]
            vertical = head_intrinsics["vertical_aperture_mm"]
            head_camera.GetFocalLengthAttr().Set(focal)
            head_camera.GetHorizontalApertureAttr().Set(horizontal)
            head_camera.GetVerticalApertureAttr().Set(vertical)
            head.update(intrinsics={"focal_length_mm": focal,
                                   "horizontal_aperture_mm": horizontal,
                                   "vertical_aperture_mm": vertical,
                                   "resolution_px": list(head_resolution),
                                   "horizontal_fov_degrees": math.degrees(2 * math.atan(horizontal / (2 * focal))),
                                   "vertical_fov_degrees": math.degrees(2 * math.atan(vertical / (2 * focal)))},
                        calibration=head_intrinsics["calibration"])
            camera_paths = {"station": station["camera_path"], "overview": "/World/Cameras/Overview",
                            "interior": "/World/Cameras/Interior", "head": head["prim_path"]}
            viewport = get_active_viewport()
            last_camera = None
            if ui_refs:
                ui_refs["instruction"].text = f"Task {station['task_id']} | Persona {persona}\n{compiled.instruction}"
                ui_refs["score"].text = "Native scoring ready."
                build_joint_controls(ui_refs["joint_panel"], task, requests, enabled=not (args.policy or args.motion_check))
            episode = {"station": station["id"], "task_id": station["task_id"], "persona": persona,
                       "robot_mount": mount, "reset_position_error_m": float(reset_error),
                       "articulation_roots": [str(p.GetPath()) for p in roots],
                       "physics_scene_count": len(physics_scenes), "physics_dt_s": task.dt,
                       "initial_robot": initial_robot, "instruction": compiled.report(), "head_camera": head}
            print(json.dumps({"event": "station_ready", "station": station["id"], "task_id": station["task_id"],
                              "instruction": compiled.instruction, "reset_position_error_m": float(reset_error)}), flush=True)
            policy = task.create_policy(args.policy) if args.policy else None
            if policy:
                set_presentation_view(stage, args.camera)
                policy_camera = CameraCapture(stage, camera_paths[args.camera],
                                              head_resolution if args.camera == "head" else (640, 480))
                for _ in range(4):
                    capture_ready(policy_camera, manager, 0, task.dt)
            step = 0
            policy_done = False
            policy_frame = policy_meta = None
            joint = "left_shoulder_roll_joint"
            joint_index = initial_robot["joint_names"].index(joint)
            motion_target = initial_robot["joint_positions_rad"][joint_index] + .12
            while app.is_running() and (args.steps is None or step < args.steps):
                if requests["restart"]:
                    requests["restart"] = False
                    queue = [requests["station"]]
                    break
                if viewport and last_camera != requests["camera"]:
                    viewport.camera_path = camera_paths[requests["camera"]]
                    last_camera = requests["camera"]
                if timeline.is_playing():
                    if policy and not policy_done:
                        if step % args.policy_interval == 0:
                            set_presentation_view(stage, args.camera)
                            policy_frame, policy_meta = capture_ready(policy_camera, manager, step, task.dt)
                        # Action-chunk executors advance at the simulator tick,
                        # independently of RGB sampling. A cached frame retains
                        # its actual timestamp so a policy can reject stale input.
                        observation = task.public_observation({args.camera: policy_frame}, {args.camera: policy_meta}, step * task.dt)
                        action = policy.step(observation, task.dt) or {}
                        if not isinstance(action, dict):
                            raise ValueError("Policy step must return an action mapping")
                        task.apply_joint_targets(action.get("joint_targets_rad", {}))
                        policy_done = bool(action.get("done", False))
                    if args.motion_check and step >= 30:
                        # Smooth command over 0.5 s; recorded as a scripted test.
                        amount = min(1., (step - 30) * task.dt / .5)
                        task.apply_joint_targets({joint: motion_target - .12 * (1 - amount)})
                    if requests["joint_targets"] is not None:
                        task.apply_joint_targets(requests["joint_targets"])
                        requests["joint_targets"] = None
                    manager.step(update_fabric=manager.is_fabric_enabled())
                    step += 1
                if not args.headless:
                    set_presentation_view(stage, requests["camera"])
                    render_without_physics(app, RenderingManager)
                if requests["evaluate"]:
                    requests["evaluate"] = False
                    result = task.score()
                    passed = sum(bool(v) for v in result["checks"].values())
                    ui_refs["score"].text = f"Success: {result['success']} | checks {passed}/{len(result['checks'])}"
            if int(manager.get_num_physics_steps()) - baseline != step:
                raise RuntimeError("Unrecorded physics ticks occurred during the scene-set episode")
            result = task.score()
            final_robot = task.observations()["robot"]
            episode.update(physics_steps=step, simulation_seconds=step * task.dt, score=result,
                           final_robot=final_robot, policy_done=policy_done)
            link_positions, _ = links.get_world_poses()
            pelvis = as_array(link_positions)[link_paths.index(config["robot_prim"] + "/pelvis")].tolist()
            episode["base_anchor_check"] = {"measured_pelvis_position_m": pelvis,
                "position_error_m": math.dist(pelvis, mount["position_m"]),
                "passed": math.dist(pelvis, mount["position_m"]) < .01}
            room_positions, _ = room_view.get_world_poses()
            episode["room_object_stability"] = [
                {"station": item[0], "object": item[1], "position_m": pos.tolist(),
                 "translation_from_initial_m": math.dist(pos.tolist(), item[3])}
                for item, pos in zip(room_objects, as_array(room_positions))]
            episode["all_active_objects_above_floor"] = all(p["position"][2] > -.02 for p in task.object_state(world=True).values())
            if args.motion_check:
                measured = final_robot["joint_positions_rad"][joint_index]
                episode["scripted_motion_check"] = {"joint": joint, "target_rad": motion_target,
                    "measured_rad": measured, "delta_rad": measured - initial_robot["joint_positions_rad"][joint_index],
                    "moved": abs(measured - initial_robot["joint_positions_rad"][joint_index]) > .025,
                    "note": "Scripted actuator diagnostic, not VLA inference or task completion."}
            report["episodes"].append(episode)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            if args.capture:
                from PIL import Image
                args.capture.mkdir(parents=True, exist_ok=True)
                episode["previews"] = []
                views = [(station["id"], station["camera_path"]), (station["id"] + "_robot", head["prim_path"])]
                if len(report["episodes"]) == 1:
                    views = [("overview", camera_paths["overview"]), ("interior", camera_paths["interior"])] + views
                if policy_camera:
                    policy_camera.close()
                    policy_camera = None
                for label, path in views:
                    set_presentation_view(stage, path)
                    # Retain the sensor's 4:3 field of view in exported ego
                    # previews; a 16:9 render product crops the vertical view.
                    resolution = ((round(args.height * head_resolution[0] / head_resolution[1]), args.height)
                                  if path == head["prim_path"] else (args.width, args.height))
                    capture = CameraCapture(stage, path, resolution)
                    try:
                        for _ in range(24):
                            frame, meta = capture_ready(capture, manager, step, task.dt)
                        image_path = args.capture / (label + ".jpg")
                        Image.fromarray(frame).save(image_path, quality=94, subsampling=0)
                        episode["previews"].append({"path": str(image_path), "camera": path,
                            "resolution": list(resolution), "capture": meta})
                    finally:
                        capture.close()
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(json.dumps({"event": "episode_complete", "station": station["id"], "steps": step,
                              "native_success": result["success"], "scripted_motion": episode.get("scripted_motion_check")}), flush=True)
        report["completed"] = True
        if args.report:
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        exit_code = 0
        return exit_code
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report.update(completed=False, error=f"{type(exc).__name__}: {exc}")
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        raise
    finally:
        if policy_camera:
            policy_camera.close()
        if task:
            task.close()
        app.close(exit_code=exit_code)


def main(argv=None):
    args = parse_args(argv)
    inputs = preflight(args)
    if args.validate_only:
        config, stations, selected = inputs
        print(json.dumps({"scene_set": config["id"], "selected_station": selected["id"],
                          "stations": [{"id": s["id"], "task_id": s["task_id"]} for s in stations],
                          "status": "manifest_and_instruction_bindings_valid"}, indent=2))
        return 0
    return run(args, inputs)


if __name__ == "__main__":
    raise SystemExit(main())
