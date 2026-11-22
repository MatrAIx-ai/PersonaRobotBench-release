"""Record actual G1 button presses, dense physical state and fresh RTX evidence.

The robot is reset before t=0. During the evaluated rollout this module sends
only robot joint-drive targets: no speaker/cap pose changes, attachments, or
injected button events. Speaker volume is reconstructed by the independent
trajectory evaluator from measured switch travel and native contact reports.
"""
from pathlib import Path
import argparse
import copy
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_manifest():
    paths = list(ROOT.glob("*.py")) + list((ROOT / "config").glob("*.json")) + list((ROOT / "scenes").glob("*.usda"))
    for name in ("kinematics.py", "motion.py", "contacts.py", "global_contacts.py", "fixtures.py", "scene_builder.py"):
        paths.append(REPO / "tasks/stamp_press_operation/_support" / name)
    paths += [REPO / "scripts" / name for name in
              ("task_kit_scene.py", "task_kit.py", "persona_task_runner.py", "task_registry.py", "background_paths.py")]
    paths.append(REPO / "home_backgrounds/task_scope.py")
    return {str(path.relative_to(REPO)): sha256(path) for path in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", choices=("A", "B"), default="A")
    parser.add_argument("--policy", choices=("baseline", "none", "wrong_button"), default="baseline")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--render-every", type=int, default=5)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--camera", choices=("Overview", "Detail"), default="Overview")
    args = parser.parse_args()
    config = json.loads((ROOT / "config/task.json").read_text())
    dt = config["physics_dt"]
    steps = args.steps or round(config.get("episode_duration_s", 15.) / dt)
    if min(steps, args.width, args.height, args.render_every) < 1:
        parser.error("Step count and render parameters must be positive")
    if args.width % 2 or args.height % 2:
        parser.error("Video dimensions must be even")
    if args.gpu is not None and args.gpu < 0:
        parser.error("GPU index must be nonnegative")
    out = args.out.resolve()
    if out.exists() and any(p.name != "launch.log" for p in out.iterdir()):
        parser.error("Choose a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    encoder = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if args.video and not encoder:
        try:
            import imageio_ffmpeg
            encoder = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            parser.error("Video requires ffmpeg, FFMPEG_BINARY, or imageio-ffmpeg")
    sources = source_manifest()
    scene = ROOT / "scenes" / (config["scene_name"] + "_g1.usda")
    from isaacsim import SimulationApp
    settings = {"headless": args.headless, "width": args.width, "height": args.height,
                "enable_crashreporter": False}
    if args.gpu is not None:
        settings.update(active_gpu=args.gpu, physics_gpu=args.gpu, multi_gpu=False, max_gpu_count=1)
    app = SimulationApp(settings)
    video_process = task = global_contacts = None
    video_log = None
    try:
        import numpy as np
        from PIL import Image
        import carb
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        import omni.graph.core as og
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.rendering_manager import RenderingManager
        from painter_speaker_volume.isaac_task import PersonalizedTask
        from painter_speaker_volume.controller import SpeakerPolicy
        from painter_speaker_volume.task_logic import evaluate
        from stamp_press_operation._support.global_contacts import GlobalRobotContacts

        context = omni.usd.get_context()
        if not context.open_stage(str(scene)):
            raise RuntimeError("Unable to open " + str(scene))
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if stage.GetCompositionErrors():
            raise RuntimeError(str(stage.GetCompositionErrors()))
        task = PersonalizedTask(args.persona)
        global_contacts = GlobalRobotContacts()
        SimulationManager.setup_simulation(dt=dt, device="cpu")
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        app.update()
        for _ in range(5):
            SimulationManager.step()
            RenderingManager.render()
        task.reset()
        home_contacts = []
        for i in range(60):
            global_contacts.begin("home_settling", i - 60)
            SimulationManager.step()
            home_contacts.extend(global_contacts.current)
        task.record_step(0.)
        initial_state = copy.deepcopy(task.trace[0])
        policy = None if args.policy == "none" else SpeakerPolicy(task, args.policy == "wrong_button")
        joint_limits = {} if policy is None else {
            name: (j.lower, j.upper) for name, j in policy.kinematics.by_name.items() if j.movable}

        rep.orchestrator.set_capture_on_play(False)
        product = rep.create.render_product("/World/Cameras/" + args.camera, (args.width, args.height))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        timeline.pause()
        for _ in range(2):
            rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=True)
        rep.orchestrator.wait_until_complete()
        capture_checks = {"captures": 0, "physics_steps_added": 0, "all_frames_fresh": True}

        def capture():
            dispatcher = og.get_node_by_path("/Render/PostProcess/SDGPipeline/PostProcessDispatcher")
            before_compute = dispatcher.get_compute_count() if dispatcher else None
            before_steps = SimulationManager.get_num_physics_steps()
            before_time = SimulationManager.get_simulation_time()
            carb_settings = carb.settings.get_settings()
            key = "/app/player/playSimulations"
            previous = carb_settings.get_as_bool(key)
            try:
                carb_settings.set_bool(key, False)
                rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
            finally:
                carb_settings.set_bool(key, previous)
            added = SimulationManager.get_num_physics_steps() - before_steps
            fresh = bool(dispatcher and dispatcher.get_compute_count() > (before_compute or 0))
            capture_checks["captures"] += 1
            capture_checks["physics_steps_added"] += added
            capture_checks["all_frames_fresh"] &= fresh
            if added or abs(SimulationManager.get_simulation_time() - before_time) > 1e-9 or not fresh:
                raise RuntimeError("RTX capture freshness or physics-clock check failed")
            frame = np.asarray(rgb.get_data())
            if frame.ndim != 3 or frame.shape[2] < 3 or not frame.size:
                raise RuntimeError("Empty RTX image")
            return frame[..., :3].astype(np.uint8).copy()

        first = capture()
        if first.std() < 5:
            raise RuntimeError("Blank initial frame")
        Image.fromarray(first).save(out / "initial.png")
        if args.video:
            video_log = (out / "ffmpeg.log").open("w")
            video_process = subprocess.Popen([
                encoder, "-y", "-loglevel", "warning", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{args.width}x{args.height}", "-r", str(1 / (dt * args.render_every)),
                "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "episode.mp4")],
                stdin=subprocess.PIPE, stderr=video_log)
        frame_count, maximum_change, peak, peak_value, peak_time = 0, 0., first, 0., 0.
        unintended, done, phase_previous = [], False, None
        start_steps = SimulationManager.get_num_physics_steps()
        start_time = SimulationManager.get_simulation_time()
        wall_start = time.monotonic()
        timeline.play()
        for step in range(steps):
            action = (policy.step(task.observations(), dt) if policy and not done else
                      {"joint_targets_rad": {}, "phase": "complete" if done else "no_action", "done": done})
            if set(action) - {"joint_targets_rad", "phase", "done"}:
                raise ValueError("Only robot drive targets and policy metadata are permitted")
            targets = action.get("joint_targets_rad", {})
            for name, value in targets.items():
                low, high = joint_limits[name]
                if not np.isfinite(value) or not low - .001 <= value <= high + .001:
                    raise ValueError("Robot target outside its vendor limits")
            done = bool(action.get("done", False))
            phase = action.get("phase", "policy")
            task.before_step(dt)
            global_contacts.begin(phase, step)
            task.apply_joint_targets(targets)
            SimulationManager.step()
            task.record_step(dt, phase, targets)
            row = task.trace[-1]
            unintended.extend(event for event in global_contacts.current
                              if not any(actor in task.paths for actor in event["actors"]))
            if phase != phase_previous:
                print(json.dumps({"time_s": row["time_s"], "phase": phase,
                                  "positions_m": row["positions_m"]}), flush=True)
                phase_previous = phase
            if step % args.render_every == 0 or step == steps - 1:
                frame = capture()
                maximum_change = max(maximum_change, float(np.abs(frame.astype(np.int16) - first.astype(np.int16)).mean()))
                value = max(row["positions_m"].values())
                if value > peak_value:
                    peak, peak_value, peak_time = frame, value, row["time_s"]
                if video_process and step % args.render_every == 0:
                    video_process.stdin.write(frame.tobytes())
                    frame_count += 1
        actual_steps = SimulationManager.get_num_physics_steps() - start_steps
        actual_time = SimulationManager.get_simulation_time() - start_time
        if actual_steps != steps or abs(actual_time - dt * steps) > 1e-5:
            raise RuntimeError("Evaluated physics clock differs from recorded trace")
        timeline.pause()
        final = capture()
        Image.fromarray(final).save(out / "final.png")
        Image.fromarray(peak).save(out / "peak.png")
        if video_process:
            video_process.stdin.close()
            code = video_process.wait(timeout=60)
            video_process = None
            if code:
                raise RuntimeError("ffmpeg failed; see ffmpeg.log")
        trace_path = out / "trace.json.gz"
        contact_path = out / "contact_events.json.gz"
        for path, data in ((trace_path, task.trace), (contact_path, global_contacts.events)):
            with path.open("wb") as stream:
                with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
                    compressed.write(json.dumps(data, separators=(",", ":")).encode())
        criteria = json.loads((ROOT / "config/success_criteria.json").read_text())
        result = evaluate(task.trace, args.persona, criteria)
        wrong = evaluate(task.trace, "B" if args.persona == "A" else "A", criteria)
        moved = any(abs(row["robot_joint_positions_rad"][name] - initial_state["robot_joint_positions_rad"][name]) > .05
                    for row in task.trace for name in initial_state["robot_joint_positions_rad"])
        runtime_checks = {
            "only_robot_drive_targets": True,
            "no_unintended_robot_contacts": not unintended,
            "initial_home_clear_of_contacts": not home_contacts,
            "fixture_cross_axis_error_below_1mm": max(max(row["cross_axis_error_m"].values()) for row in task.trace) < .001,
            "source_files_unchanged_during_run": source_manifest() == sources,
            "fresh_render_graph_every_capture": capture_checks["all_frames_fresh"],
            "rendered_motion_visible_when_robot_moves": not moved or maximum_change > .25,
            "exact_physics_clock": True,
            "volume_display_matches_reconstructed_events": (
                task.volume_percent == result.get("metrics", {}).get("final_volume_percent") and
                len(task.volume_events) == len(result.get("metrics", {}).get("events", [])) and
                all(actual["button"] == scored["button"] and
                    abs(actual["confirmed_time_s"] - scored["confirmed_s"]) < 1e-9
                    for actual, scored in zip(task.volume_events, result.get("metrics", {}).get("events", [])))),
        }
        from importlib.metadata import version
        report = {"task": config["scene_name"], "task_id": 87, "persona": args.persona,
                  "policy": args.policy, "policy_done": done,
                  "success": bool(result["success"] and all(runtime_checks.values())),
                  "evaluation": result, "wrong_persona_evaluation": wrong,
                  "runtime_checks": runtime_checks, "initial_state": initial_state,
                  "initial_state_sha256": hashlib.sha256(json.dumps(initial_state, sort_keys=True).encode()).hexdigest(),
                  "physical_contacts": task.ledger.report(), "unintended_robot_contacts": unintended,
                  "volume_display_events": task.volume_events,
                  "final_volume_display_percent": task.volume_percent,
                  "home_settling_contacts": home_contacts, "all_robot_contact_summary": global_contacts.summary,
                  "physics_steps": actual_steps, "elapsed_simulation_s": actual_time,
                  "physics_dt": dt, "wall_seconds": time.monotonic() - wall_start,
                  "capture_diagnostics": {**capture_checks, "maximum_rgb_mean_change": maximum_change,
                                          "robot_motion_over_0p05rad": moved},
                  "peak_frame": {"time_s": peak_time, "maximum_button_travel_m": peak_value},
                  "video_frames": frame_count, "video_fps": 1 / (dt * args.render_every),
                  "simulator": version("isaacsim"), "render_device_index": args.gpu,
                  "physics_device": "cpu", "renderer": "Isaac Sim RTX",
                  "scene": str(scene.relative_to(REPO)), "scene_sha256": sha256(scene),
                  "source_sha256": sources, "trace_sha256": sha256(trace_path),
                  "contact_events_sha256": sha256(contact_path),
                  "controller_ik": [] if policy is None else policy.ik_reports,
                  "controller_selection": None if policy is None else policy.selection,
                  "controller_phases": [] if policy is None else policy.phase_history,
                  "actuation": "Named robot joint-position drives only after t=0; native fingertips press passive caps",
                  "measurement": "120 Hz cap displacement and velocity in measured speaker-body coordinates; native PhysX G1 contacts",
                  "limitations": "Scripted reference policy with explicit persona and simulator state; fixed-base G1; no perception, locomotion, or learned policy claim"}
        artifacts = ["initial.png", "peak.png", "final.png"] + (["episode.mp4"] if args.video else [])
        report["artifacts"] = {name: sha256(out / name) for name in artifacts}
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"success": report["success"], "evaluation": result,
                          "runtime_checks": runtime_checks, "report": str(out / "report.json")}, indent=2), flush=True)
        rgb.detach()
        product.destroy()
    except Exception:
        import traceback
        error = traceback.format_exc()
        (out / "failure.json").write_text(json.dumps({"error": error}, indent=2) + "\n")
        if task is not None and task.trace:
            (out / "partial_trace.json").write_text(json.dumps(task.trace) + "\n")
        raise
    finally:
        if task is not None:
            task.close()
        if global_contacts is not None:
            global_contacts.subscription = None
        if video_process is not None:
            video_process.stdin.close()
            video_process.wait(timeout=60)
        if video_log is not None:
            video_log.close()
        app.close()
