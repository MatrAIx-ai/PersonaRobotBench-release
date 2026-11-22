"""Physical G1 episodes with dense state traces, contact evidence and RTX video.

Fixture state is never commanded during an episode. Only robot position-drive
targets are submitted. Initial robot reset is explicitly outside the evaluated
trajectory. Scoring is recomputed from the recorded physical state history.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import time

REPO = Path(__file__).resolve().parents[3]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_manifest(root):
    """Hash the delivered task and its tracked repository helpers, excluding results."""
    paths = list((root / "config").glob("*.json")) + list((root / "scenes").glob("*.usda"))
    paths += list(root.glob("*.py"))
    paths += list((root / "_support").rglob("*.py"))
    paths += list((root / "tests").rglob("*.py"))
    paths += [REPO / name for name in (
        "scripts/task_kit_scene.py", "scripts/persona_task_runner.py", "scripts/isaac_python.sh")]
    return {str(p.relative_to(REPO)): sha256(p) for p in sorted(set(paths))}


def load_logic(root):
    spec = importlib.util.spec_from_file_location(root.name + "_logic", root / "task_logic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(task_root):
    root = Path(task_root).resolve()
    config = json.loads((root / "config/task.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", choices=("A", "B"), default="A")
    parser.add_argument("--policy", default="baseline",
                        help="baseline, none, or module:factory; factory(context) returns step(observation, dt)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--render-every", type=int, default=5)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--camera", choices=("Overview", "Detail"), default="Overview")
    parser.add_argument("--no-cue", action="store_true", help="Shutter negative control: subject never signals readiness")
    parser.add_argument("--cue-time", type=float, help="Explicit external cue time for controlled tests; not supplied to policy")
    parser.add_argument("--cameras", help="Comma-separated camera prim paths whose latest RGB frames are added to policy observations under 'cameras'")
    parser.add_argument("--camera-resolution", default="640x400", help="WIDTHxHEIGHT for --cameras frames")
    args = parser.parse_args()
    policy_cameras = [path.strip() for path in (args.cameras or "").split(",") if path.strip()]
    try:
        camera_width, camera_height = (int(value) for value in args.camera_resolution.lower().split("x"))
    except ValueError:
        parser.error("--camera-resolution must use WIDTHxHEIGHT")
    if min(camera_width, camera_height) < 1:
        parser.error("--camera-resolution values must be positive")
    persona_record = json.loads((root / "config/personas.json").read_text())[args.persona]
    if args.policy not in ("baseline", "none") and (args.policy.count(":") != 1 or not all(args.policy.split(":"))):
        parser.error("--policy must be baseline, none, or module:factory")
    if min(args.render_every, args.width, args.height) < 1:
        parser.error("render settings must be positive")
    if args.width % 2 or args.height % 2:
        parser.error("video resolution must have even width and height")
    if args.cue_time is not None and (not math.isfinite(args.cue_time) or args.cue_time < 0):
        parser.error("--cue-time must be finite and non-negative")
    if args.no_cue and args.cue_time is not None:
        parser.error("--no-cue and --cue-time are mutually exclusive")
    if (args.no_cue or args.cue_time is not None) and root.name != "portrait_shutter_timing":
        parser.error("cue options only apply to the shutter task")
    dt = config["physics_dt"]
    steps = args.steps if args.steps is not None else int(round(config["episode_duration_s"] / dt))
    if steps < 1:
        parser.error("--steps must be positive")
    policy_label = args.policy if args.policy in ("baseline", "none") else "external"
    out = (args.out or root / "outputs" / f"{args.persona}_seed{args.seed}_{policy_label}").resolve()
    if out.exists():
        if not out.is_dir():
            parser.error("--out must name a new output directory, not an existing file")
        # Shell wrappers may open launch.log before invoking this program. No
        # other existing content is accepted, including interrupted-run media.
        previous_content = [p.name for p in out.iterdir() if p.name != "launch.log"]
        if previous_content:
            parser.error("Output directory is not fresh (only launch.log may exist). Choose a new --out directory.")
    out.mkdir(parents=True, exist_ok=True)
    scene = root / "scenes" / (root.name + "_g1.usda")
    if not scene.exists():
        parser.error("Build this task's scenes first with build_scene.py")
    scene_hash = sha256(scene)
    sources = source_manifest(root)
    logic = load_logic(root)
    from isaacsim import SimulationApp
    launcher_config = {"headless": args.headless, "width": args.width, "height": args.height,
                       "enable_crashreporter": False}
    pinned_gpu = os.environ.get("PERSONABENCH_GPU")
    if pinned_gpu is not None:
        # Pin rendering and physics to one device on shared multi-GPU machines
        # (task-local launch.py --gpu). Unset: Kit's default device selection.
        launcher_config.update(active_gpu=int(pinned_gpu), physics_gpu=int(pinned_gpu), multi_gpu=False)
    app = SimulationApp(launcher_config)
    video_process = None
    video_log = None
    ledger = None
    global_contacts = None
    exit_code = 0
    try:
        import numpy as np
        from PIL import Image
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        import omni.graph.core as og
        import carb
        from pxr import Gf, UsdGeom
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.rendering_manager import RenderingManager
        from .kinematics import USDJointKinematics
        from .motion import as_numpy, apply_targets, read_joint_positions
        from .contacts import ContactLedger
        from .fixtures import PressReleaseSensor
        from .global_contacts import GlobalRobotContacts
        from .snapshot import physical_snapshot

        if not omni.usd.get_context().open_stage(str(scene)):
            raise RuntimeError("Failed to open task scene")
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if stage.GetCompositionErrors():
            raise RuntimeError(str(stage.GetCompositionErrors()))
        fixtures = json.loads((root / "config/fixture_metadata.json").read_text())
        kinematics = USDJointKinematics(stage)
        joint_limits = {name: (joint.lower, joint.upper) for name, joint in kinematics.by_name.items() if joint.movable}
        robot = Articulation("/World/Robot")
        bodies = {f["name"]: RigidPrim(f["body_path"]) for f in fixtures}
        paths = {f["body_path"]: f["name"] for f in fixtures}
        ledger = ContactLedger(list(paths))
        global_contacts = GlobalRobotContacts()
        timeline = omni.timeline.get_timeline_interface()
        SimulationManager.setup_simulation(dt=dt, device="cpu")
        timeline.play()
        # Tensor initialization precedes the evaluated rollout.
        for _ in range(5):
            SimulationManager.step()
            app.update()
        home = np.zeros((1, len(robot.dof_names)), dtype=np.float32)
        robot.set_dof_positions(home)
        robot.set_dof_velocities(np.zeros_like(home))
        robot.set_dof_position_targets(home)
        home_contacts = []
        for settling_step in range(60):
            global_contacts.begin("home_settling", settling_step - 60)
            SimulationManager.step()
            if settling_step >= 50:
                home_contacts.extend(event for event in global_contacts.current if event["impulse_Ns"] > 1e-6)
        if args.policy == "baseline":
            from .push_controller import PushController
            policy = PushController(robot, kinematics, config, args.persona)
        else:
            policy = None
        external_policy_source = None
        if policy_label == "external":
            module_name, factory_name = args.policy.split(":")
            module = importlib.import_module(module_name)
            # Supply data rather than mutable simulator handles. External policies
            # must obey the same drive-target-only contract as the baseline.
            context = {"task": root.name, "instruction": config["instruction"],
                       "persona": args.persona, "persona_preferences": persona_record,
                       "physics_dt": dt, "joint_names": list(robot.dof_names),
                       "joint_limits_rad": joint_limits, "fixtures": fixtures,
                       "initial_joint_positions_rad": read_joint_positions(robot)}
            policy = getattr(module, factory_name)(copy.deepcopy(context))
            if not callable(getattr(policy, "step", None)):
                raise TypeError("External policy factory must return an object with step(observation, dt)")
            if getattr(module, "__file__", None):
                source = Path(module.__file__).resolve()
                external_policy_source = {"file": str(source), "sha256": sha256(source)}

        rep.orchestrator.set_capture_on_play(False)
        product = rep.create.render_product("/World/Cameras/" + args.camera, (args.width, args.height))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        policy_annotators = {}
        policy_products = []
        for camera_path in policy_cameras:
            camera_product = rep.create.render_product(camera_path, (camera_width, camera_height))
            camera_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            camera_rgb.attach(camera_product)
            policy_products.append(camera_product)
            policy_annotators[camera_path.rsplit("/", 1)[-1].lower()] = camera_rgb
        policy_frames = {name: None for name in policy_annotators}
        policy_frame_metadata = {}
        policy_frame_sequence = 0
        portrait_product = portrait_rgb = None
        if root.name == "portrait_shutter_timing":
            portrait_product = rep.create.render_product("/World/Cameras/Portrait", (800, 800))
            portrait_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            portrait_rgb.attach(portrait_product)
        for _ in range(8):
            RenderingManager.render()
        # Replicator's graph must evaluate before RGB annotators are populated.
        # Warm it at zero elapsed time, before the evaluated episode clock.
        timeline.pause()
        for _ in range(2):
            rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=True)
        rep.orchestrator.wait_until_complete()

        capture_diagnostics = {"captures": 0, "dispatcher_advanced_every_capture": True,
                               "physics_steps_added_by_capture": 0}

        def capture_current_state():
            """Synchronize Replicator without advancing evaluated physics.

            A plain render update can leave RGB annotators cached. Replicator's
            explicit step waits for graph capture and post-render completion.
            Its internal app updates run with physics stepping disabled.
            """
            dispatcher = og.get_node_by_path("/Render/PostProcess/SDGPipeline/PostProcessDispatcher")
            before_compute = dispatcher.get_compute_count() if dispatcher else None
            before_steps = SimulationManager.get_num_physics_steps()
            before_time = SimulationManager.get_simulation_time()
            settings = carb.settings.get_settings()
            playing_simulations = settings.get_as_bool("/app/player/playSimulations")
            try:
                settings.set_bool("/app/player/playSimulations", False)
                rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
            finally:
                settings.set_bool("/app/player/playSimulations", playing_simulations)
            added = SimulationManager.get_num_physics_steps() - before_steps
            capture_diagnostics["captures"] += 1
            capture_diagnostics["physics_steps_added_by_capture"] += added
            advanced = bool(dispatcher and dispatcher.get_compute_count() > before_compute)
            capture_diagnostics["dispatcher_advanced_every_capture"] &= advanced
            if added or abs(SimulationManager.get_simulation_time() - before_time) > 1e-9:
                raise RuntimeError("Rendering advanced physics unexpectedly")
            if not advanced:
                raise RuntimeError("Replicator did not evaluate a fresh capture")

        def pixels(annotator=rgb):
            data = np.asarray(annotator.get_data())
            if data.ndim != 3 or data.shape[2] < 3 or data.size == 0:
                raise RuntimeError("RTX camera produced no RGB frame")
            return data[..., :3].astype(np.uint8).copy()

        def refresh_policy_frames(step):
            nonlocal policy_frame_sequence
            policy_frame_sequence += 1
            for name, annotator in policy_annotators.items():
                policy_frames[name] = pixels(annotator)
                policy_frame_metadata[name] = {
                    "frame_index": policy_frame_sequence, "physics_step": step,
                    "time_s": step * dt, "capture_source": "fresh_replicator_graph",
                }

        capture_current_state()
        refresh_policy_frames(0)
        initial_pixels = pixels()
        if float(initial_pixels.std()) < 5:
            raise RuntimeError("Initial RGB capture is blank")
        Image.fromarray(initial_pixels).save(out / "initial.png")
        frames = 0
        if args.video:
            video_log = (out / "ffmpeg.log").open("w")
            video_process = subprocess.Popen([
                "ffmpeg", "-y", "-loglevel", "warning", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{args.width}x{args.height}", "-r", str(1 / (dt * args.render_every)),
                "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "episode.mp4")],
                stdin=subprocess.PIPE, stderr=video_log)
        rng = np.random.default_rng(args.seed)
        cue_time = None
        if root.name == "portrait_shutter_timing" and not args.no_cue:
            cue_time = args.cue_time if args.cue_time is not None else float(rng.uniform(*config["readiness_delay_range_s"]))
        readiness = False
        lamp_updated = False
        capture_count = 0
        sensor_config = dict(logic.DEFAULT_CONFIG, **config.get("evaluation", {}))
        shutter_sensor = (PressReleaseSensor(sensor_config["press_on_m"],
                                            sensor_config["release_m"], sensor_config["debounce_s"])
                          if root.name == "portrait_shutter_timing" else None)
        capture_samples = []
        start_steps = SimulationManager.get_num_physics_steps()
        start_time = SimulationManager.get_simulation_time()
        wall_start = time.monotonic()

        def observe(t, contacts, phase):
            positions, velocities, cross_axis = {}, {}, {}
            for f in fixtures:
                name = f["name"]
                p, q = bodies[name].get_world_poses()
                linear, angular = bodies[name].get_velocities()
                p = as_numpy(p)[0]
                linear = as_numpy(linear)[0]
                index = "XYZ".index(f["axis"])
                direction = f.get("direction", 1)
                delta = p - np.array(f["position"])
                positions[name] = float(direction * delta[index])
                velocities[name] = float(direction * linear[index])
                cross_axis[name] = float(np.linalg.norm(np.delete(delta, index)))
            return {"time_s": t, "positions_m": positions, "velocities_m_s": velocities,
                    "robot_contacts": contacts, "readiness": readiness, "phase": phase,
                    "cross_axis_error_m": cross_axis,
                    "robot_joint_positions_rad": read_joint_positions(robot)}

        trace = [observe(0., {name: False for name in bodies}, "initial")]
        initial_state = {k: trace[0][k] for k in ("positions_m", "velocities_m_s", "robot_joint_positions_rad")}
        initial_state.update(physical_snapshot(robot, bodies, stage, readiness))
        unintended_contacts = []
        maximum_target_limit_excess = 0.
        timeline.play()
        peak_pixels = initial_pixels
        peak_value = 0.
        peak_time = 0.
        maximum_rgb_mean_change = 0.
        phase_before = None
        policy_done = False
        for step in range(steps):
            t_before = step * dt
            readiness = cue_time is not None and t_before >= cue_time
            if readiness and not lamp_updated:
                material = stage.GetPrimAtPath("/World/Looks/red/Surface")
                # Session-only visual signal; no physical task state is changed.
                material.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(.15, .85, .28))
                lamp_updated = True
                if policy_annotators:
                    capture_current_state()
                    refresh_policy_frames(step)
            observation = copy.deepcopy(dict(trace[-1], readiness=readiness, time_s=t_before,
                                             instruction=config["instruction"], persona=args.persona,
                                             persona_preferences=persona_record))
            if policy_annotators:
                # Owned buffers and explicit sample times at the declared render cadence.
                observation["cameras"] = {name: frame.copy()
                                          for name, frame in policy_frames.items()}
                observation["camera_metadata"] = copy.deepcopy(policy_frame_metadata)
            action = ((policy.step(observation, dt) or {}) if policy and not policy_done
                      else {"joint_targets_rad": {}, "phase": "complete" if policy_done else "hold", "done": policy_done})
            if not isinstance(action, dict) or set(action) - {"joint_targets_rad", "phase", "done"}:
                raise ValueError("Policy action must contain only joint_targets_rad, phase, and done")
            policy_done = bool(action.get("done", False))
            for name, value in action.get("joint_targets_rad", {}).items():
                low, high = joint_limits[name]
                excess = max(low - value, value - high, 0.)
                maximum_target_limit_excess = max(maximum_target_limit_excess, excess)
                if excess > .001:
                    raise RuntimeError(f"Robot target exceeds vendor joint limit: {name} = {value}")
            ledger.begin_step(step, dt)
            global_contacts.begin(action.get("phase", "external"), step)
            apply_targets(robot, action.get("joint_targets_rad", {}))
            SimulationManager.step()
            contacts = {name: path in ledger.contact_bodies for path, name in paths.items()}
            row = observe((step + 1) * dt, contacts, action.get("phase", "external"))
            row["joint_targets_rad"] = dict(action.get("joint_targets_rad", {}))
            trace.append(row)
            # Intended manipulation contacts involve one of the moving controls.
            # Static furniture, guides, floor, and robot self-contact are audited.
            for event in global_contacts.current:
                if event["impulse_Ns"] > 1e-6 and not any(actor in paths for actor in event["actors"]):
                    unintended_contacts.append(event)
            if phase_before != row["phase"]:
                print(json.dumps({"time_s": row["time_s"], "phase": row["phase"], "positions_m": row["positions_m"]}), flush=True)
                phase_before = row["phase"]
            shutter_crossing = False
            shutter_event = None
            if "shutter" in row["positions_m"]:
                current_shutter = row["positions_m"]["shutter"]
                shutter_event = shutter_sensor.update(row["time_s"], current_shutter)
                shutter_crossing = shutter_event is not None and shutter_event["kind"] == "press"
            if step % args.render_every == 0 or shutter_crossing or step == steps - 1:
                capture_current_state()
                frame = pixels()
                maximum_rgb_mean_change = max(maximum_rgb_mean_change, float(np.abs(
                    frame.astype(np.int16) - initial_pixels.astype(np.int16)).mean()))
                value = max(row["positions_m"].values())
                if value > peak_value:
                    peak_value, peak_time, peak_pixels = value, row["time_s"], frame
                if video_process and step % args.render_every == 0:
                    video_process.stdin.write(frame.tobytes())
                    frames += 1
                refresh_policy_frames(step + 1)
                if shutter_crossing and portrait_rgb is not None:
                    capture_count += 1
                    name = f"portrait_{capture_count:02d}.png"
                    Image.fromarray(pixels(portrait_rgb)).save(out / name)
                    capture_samples.append({"time_s": shutter_event["time_s"],
                                            "confirmed_time_s": row["time_s"],
                                            "readiness_at_confirmation": readiness, "file": name})
        actual_time = SimulationManager.get_simulation_time() - start_time
        actual_steps = SimulationManager.get_num_physics_steps() - start_steps
        if actual_steps != steps or abs(actual_time - steps * dt) > 1e-5:
            raise RuntimeError(f"Physics clock drift: {actual_steps} steps, {actual_time}s, expected {steps} x {dt}")
        timeline.pause()
        capture_current_state()
        final_pixels = pixels()
        Image.fromarray(final_pixels).save(out / "final.png")
        Image.fromarray(peak_pixels).save(out / "peak.png")
        if video_process:
            video_process.stdin.close()
            code = video_process.wait(timeout=60)
            video_process = None
            if code:
                raise RuntimeError(f"ffmpeg exited with status {code}; see ffmpeg.log")
        trace_path = out / "trace.json"
        trace_path.write_text(json.dumps(trace, separators=(",", ":")) + "\n")
        contact_path = out / "contact_events.json.gz"
        with contact_path.open("wb") as handle:
            with gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as stream:
                stream.write(json.dumps(global_contacts.events, separators=(",", ":")).encode())
        evaluation = logic.evaluate(trace, args.persona, config)
        other = logic.evaluate(trace, "B" if args.persona == "A" else "A", config)
        captures_match = True
        if shutter_sensor is not None:
            expected = evaluation.get("metrics", {}).get("confirmed_exposures", [])
            captures_match = len(capture_samples) == len(expected) and all(
                abs(saved["time_s"] - scored["onset_s"]) < 1e-9
                and abs(saved["confirmed_time_s"] - scored["confirmed_s"]) < 1e-9
                and (out / saved["file"]).is_file()
                for saved, scored in zip(capture_samples, expected))
        cross_axis_error = max(max(r["cross_axis_error_m"].values()) for r in trace)
        observed_motion = any(abs(row["robot_joint_positions_rad"][name] - initial_state["robot_joint_positions_rad"][name]) > .05
                              for row in trace for name in initial_state["robot_joint_positions_rad"])
        runtime_checks = {"no_unintended_robot_contacts": not unintended_contacts,
                          "initial_home_clear_of_contacts": not home_contacts,
                          "capture_artifacts_match_scored_events": captures_match,
                          "fixture_cross_axis_error_below_1mm": cross_axis_error < .001,
                          "source_files_unchanged_during_run": source_manifest(root) == sources,
                          "external_policy_source_unchanged": external_policy_source is None or sha256(external_policy_source["file"]) == external_policy_source["sha256"],
                          "robot_targets_within_vendor_limits_1mrad_tolerance": maximum_target_limit_excess <= .001,
                          "fresh_render_graph_every_capture": capture_diagnostics["dispatcher_advanced_every_capture"],
                          "rendered_motion_visible_when_robot_moves": not observed_motion or maximum_rgb_mean_change > .25,
                          "exact_physics_clock": True}
        from importlib.metadata import version
        report = {"task": root.name, "persona": args.persona, "seed": args.seed,
                  "instruction": config["instruction"], "persona_record": persona_record,
                  "policy": args.policy, "success": evaluation["success"] and all(runtime_checks.values()),
                  "policy_done": policy_done, "external_policy_source": external_policy_source,
                  "evaluation": evaluation, "runtime_checks": runtime_checks,
                  "wrong_persona_evaluation": other, "simulator": version("isaacsim"),
                  "physics_dt": dt, "physics_steps": actual_steps, "elapsed_simulation_s": actual_time,
                  "wall_seconds": time.monotonic() - wall_start, "external_readiness_time_s": cue_time,
                  "physical_contacts": ledger.report(), "capture_events": capture_samples,
                  "all_robot_contact_summary": global_contacts.summary,
                  "unintended_robot_contacts": unintended_contacts,
                  "final_home_settling_contacts": home_contacts,
                  "unintended_contact_impulse_threshold_Ns": 1e-6,
                  "peak_frame": {"time_s": peak_time, "maximum_fixture_stroke_m": peak_value},
                  "capture_diagnostics": {**capture_diagnostics, "maximum_rgb_mean_change_from_initial_8bit": maximum_rgb_mean_change,
                                          "robot_motion_over_0p05rad": observed_motion},
                  "video_frames": frames, "video_fps": 1 / (dt * args.render_every),
                  "initialization": "Robot poses reset only before t=0; controls loaded from common USD; 60 settling steps before recording",
                  "actuation": "Only named robot joint-position drive targets during evaluated rollout; no task-body pose writes or attachments",
                  "scene": str(scene.relative_to(REPO)), "scene_sha256": scene_hash,
                  "source_sha256": sources, "initial_state": initial_state,
                  "initial_state_sha256": hashlib.sha256(json.dumps(initial_state, sort_keys=True).encode()).hexdigest(),
                  "scope": config["scope"], "modeling_limits": config["modeling_limits"],
                  "render_device_index": None if pinned_gpu is None else int(pinned_gpu),
                  "physics_device": "cpu", "renderer": "Isaac Sim RTX",
                  "render_settings": {"camera": args.camera, "width": args.width, "height": args.height,
                                      "render_every_physics_steps": args.render_every, "headless": args.headless,
                                      "video_enabled": args.video, "portrait_resolution": [800, 800] if shutter_sensor else None,
                                      "policy_cameras": policy_cameras, "policy_camera_resolution": [camera_width, camera_height]},
                  "trace_sha256": sha256(trace_path),
                  "contact_events_file": contact_path.name, "contact_events_sha256": sha256(contact_path),
                  "maximum_robot_target_limit_excess_rad": maximum_target_limit_excess,
                  "maximum_cross_axis_error_m": cross_axis_error,
                  "original_scene_unchanged": sha256(scene) == scene_hash}
        if policy is not None:
            report["controller_ik"] = getattr(policy, "ik_reports", [])
            report["controller_phases"] = getattr(policy, "phase_history", [])
        generated_artifacts = ["initial.png", "peak.png", "final.png"]
        if args.video:
            generated_artifacts.append("episode.mp4")
        generated_artifacts.extend(event["file"] for event in capture_samples)
        report["artifacts"] = {name: sha256(out / name) for name in generated_artifacts}
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"success": report["success"], "checks": evaluation.get("checks"),
                          "runtime_checks": runtime_checks,
                          "report": str(out / "report.json")}, indent=2), flush=True)
        rgb.detach()
        product.destroy()
        for annotator in policy_annotators.values():
            annotator.detach()
        for camera_product in policy_products:
            camera_product.destroy()
        if portrait_rgb is not None:
            portrait_rgb.detach()
            portrait_product.destroy()
    except Exception:
        exit_code = 1
        import traceback
        message = traceback.format_exc()
        print(message, flush=True)
        (out / "failure.json").write_text(json.dumps({"error": message}, indent=2) + "\n")
        if "trace" in locals():
            (out / "partial_trace.json").write_text(json.dumps(trace, separators=(",", ":")) + "\n")
        raise
    finally:
        if ledger is not None:
            ledger.close()
        if global_contacts is not None:
            global_contacts.subscription = None
        if video_process is not None:
            video_process.stdin.close()
            video_process.wait(timeout=60)
        if video_log is not None:
            video_log.close()
        app.close(exit_code=exit_code)
