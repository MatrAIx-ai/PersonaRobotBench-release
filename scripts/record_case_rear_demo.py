#!/usr/bin/env python3
"""Record real Astra plans and measured robot-only contact execution.

Astra receives RGB, personalized language, joints and action history. It
selects targets, operation order and travel. The disclosed calibrated motor
layer uses authored geometry and measured object/fixture states. It emits
robot joint targets only; task objects and passive joints are not driven.
Native history scoring, contacts, source hashes and real model receipts are
archived separately. Explicit diagnostics do not call the model.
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
sys.path[:0] = [str(ROOT), str(ROOT / "tasks"), str(ROOT / "backup_tasks")]
from scripts.repository_paths import repository_path
from persona_bridge.astra import atomic_json, load_json
from scripts.probe_task_inference import (
    CameraCapture, as_array, camera_world_transform, configure_camera, gpu_snapshot, robot_sample,
)
from scripts.record_gr00t_task_video import model_environment, stop_worker


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


CURRENT_TASK='domino_cascade_start'
def source_hashes():
    result={}
    paths=list((repository_path('tasks/'+CURRENT_TASK, ROOT)).rglob('*.py'))+list((repository_path('tasks/'+CURRENT_TASK, ROOT)/'config').glob('*.json'))
    paths+=list((repository_path('tasks/'+CURRENT_TASK, ROOT)/'scenes').glob('*.usda'))+list((ROOT/'scripts/new_interactions').glob('*.py'))
    paths+=[Path(__file__)]+[ROOT/'scripts'/n for n in ('mechanism_fixture_repair.py','record_repaired_mechanism_demo.py','clear_mechanism_controller.py','case_rear_controller.py','mechanism_plan_controller.py','interaction_plan_controller.py','interaction_plan_skills.py','codex_interaction_plan_worker.py','task_kit.py','task_kit_isaac.py','probe_task_inference.py','robot_video_composite.py','visual_press_controller.py')]
    paths+=list((repository_path('tasks/portrait_shutter_timing/_support', ROOT)).glob('*.py'))
    for path in paths:result[path.relative_to(ROOT).as_posix()]=sha(path)
    from scripts.presentation_provenance import add_presentation_sources
    add_presentation_sources(result)
    # Other task overlays are not dependencies of this episode.
    for name in list(result):
        if name.startswith('presentation/scenes/') and Path(name).stem not in (CURRENT_TASK+'_polished',CURRENT_TASK+'_physical_repair'):
            del result[name]
    return result


def write_gzip(path, value):
    with Path(path).open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
            compressed.write(json.dumps(value, separators=(",", ":"), allow_nan=False).encode())


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("domino_cascade_start","form_privacy_shield","reusable_case_fastening"), default="domino_cascade_start")
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--physics-gpu", type=int, default=0)
    parser.add_argument("--skip-driver-check", action="store_true")
    parser.add_argument("--persona", choices=("A", "B", "C"), default="A")
    parser.add_argument("--duration", type=float, default=100.)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--worker-python", type=Path, default=ROOT / ".runtime/astra-client/bin/python")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--response-timeout", type=float, default=240.)
    parser.add_argument("--max-decisions", type=int, default=12)
    parser.add_argument("--press-depth", type=float, default=.015)
    parser.add_argument("--surface-radius", type=int, default=12)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--diagnostic-plan", default='[ {"operation":"push","target":"d0_0","value":0.045} ]', help="Explicit JSON no-model operation plan")
    parser.add_argument("--diagnostic-pixel", type=int, nargs=2,
                        help="Explicit controller diagnostic without model inference; never a model result")
    args = parser.parse_args()
    for name, low, high in (("duration", 1., 180.), ("response_timeout", 1., 900.), ("press_depth", .005, .024)):
        value = getattr(args, name)
        if not math.isfinite(value) or not low <= value <= high:
            parser.error(f"{name} must be in [{low}, {high}]")
    if not 1 <= args.max_decisions <= 64 or not 2 <= args.surface_radius <= 12:
        parser.error("Use 1..64 decisions and a depth patch radius of 2..12")
    # Model authentication stays in the local Codex CLI; this worker has no API credential.
    if args.ffmpeg is None and not (args.no_video or args.preview_only):
        args.ffmpeg = Path(json.loads((ROOT / ".runtime/video_tools.json").read_text())["ffmpeg"])
    args.output = args.output.resolve()
    return args


def main():
    args = arguments()
    global CURRENT_TASK
    CURRENT_TASK=args.task
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    inputs, exchange, observations = [out / name for name in ("inputs", "exchange", "observations")]
    for directory in (inputs, exchange, observations):
        directory.mkdir()
    task_root = repository_path("tasks/"+args.task, ROOT)
    config = json.loads((task_root / "config/task.json").read_text())
    profile = json.loads((task_root / "config/personas.json").read_text())[args.persona]
    compiled = SimpleNamespace(instruction=config["instruction"] + " " + profile["preference_text"])
    atomic_json(inputs / "profile.json", profile)
    atomic_json(inputs / "instruction.json", {"instruction": compiled.instruction,
        "method": "Exact raw instruction plus authored persona preference_text; no hidden cue schedule"})
    scene = ROOT / "presentation/scenes" / (args.task+"_physical_repair.usda")
    dt, fps, ego_size, view_size, video_size = config["physics_dt"], 15, (640, 480), (1440, 810), (1920, 1080)
    steps_per_frame = round(1 / (dt * fps))
    total_frames = round(args.duration * fps)
    steps = total_frames * steps_per_frame
    report = {"schema_version": 1, "status": "starting", "task_id": config["task_id"], "persona": args.persona,
        "created_utc": datetime.now(timezone.utc).isoformat(), "model": "gpt-6-astra",
        "real_model_inference": not args.preview_only and args.diagnostic_pixel is None,
        "scope": "Astra RGB/instruction plan + authored fixture geometry and measured travel feedback + native finger contact",
        "raw_instruction": config["instruction"], "instruction": compiled.instruction,
        "scene": str(scene.relative_to(ROOT)), "scene_sha256": sha(scene), "source_sha256": source_hashes(),
        "physics_dt": dt, "steps": steps, "press_depth_m": args.press_depth, "surface_radius": args.surface_radius,
        "inference_calls": [], "skills": [], "gpu": gpu_snapshot("before_isaac", args.gpu), "inference_transport": "Codex CLI via local SSH broker", "deployment_gpu": args.gpu,
        "video": {"resolution": video_size, "fps": fps, "time_basis": "simulation time; API waits omitted"}}
    started, exit_code = time.monotonic(), 1
    app = task = ego = camera = portrait = depth_annotator = worker = encoder = None
    worker_log = encoder_log = camera_log = None
    global_contacts = None
    try:
        atomic_json(out / "report.json", report)
        from isaacsim import SimulationApp
        original_argv = sys.argv
        sys.argv = sys.argv[:1]
        app = SimulationApp({"headless": True, "hide_ui": True, "disable_viewport_updates": True,
            "width": view_size[0], "height": view_size[1], "active_gpu": args.gpu, "physics_gpu": args.physics_gpu,
            "extra_args": ["--allow-root"] + (["--/rtx/verifyDriverVersion/enabled=false"] if args.skip_driver_check else []),
            "multi_gpu": False, "max_gpu_count": 1, "renderer": "RealTimePathTracing",
            "max_bounces": 3, "max_specular_transmission_bounces": 1, "max_volume_bounces": 0,
            "samples_per_pixel_per_frame": 1, "anti_aliasing": 4, "denoiser": False, "sync_loads": True})
        sys.argv = original_argv
        import numpy as np
        from PIL import Image
        import carb.settings
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.experimental.prims import RigidPrim
        import importlib
        PersonalizedTask=importlib.import_module(args.task+".isaac_task").PersonalizedTask
        from guided_tile_assistance._support.global_contacts import GlobalRobotContacts
        from scripts.robot_video_composite import RobotVideoCompositor

        timeline = omni.timeline.get_timeline_interface()
        context = omni.usd.get_context()
        if not context.open_stage(str(scene)):
            raise RuntimeError("Cannot open repaired mechanism scene")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        report['stage_metadata']={'meters_per_unit':float(UsdGeom.GetStageMetersPerUnit(stage)),'up_axis':str(UsdGeom.GetStageUpAxis(stage))}
        if report['stage_metadata']!={'meters_per_unit':1.0,'up_axis':'Z'}:raise RuntimeError('Mechanism scenes require meters and Z up')
        if stage.GetCompositionErrors():
            raise RuntimeError("Scene composition failed")
        task = PersonalizedTask(args.persona)
        global_contacts = GlobalRobotContacts()
        SimulationManager.setup_simulation(dt=dt, device="cpu")
        timeline.play()
        app.update()
        for _ in range(5):
            SimulationManager.step()
        task.reset()
        # Common initial robot pose, established during reset before the
        # scored episode. This avoids the original hands resting on the table.
        q=as_array(task.robot.get_dof_positions()).copy()
        safe={'left_shoulder_pitch_joint':.2,'right_shoulder_pitch_joint':.2,
              'left_shoulder_roll_joint':1.4,'right_shoulder_roll_joint':-1.4,
              'left_elbow_joint':.8,'right_elbow_joint':.8,
              'left_hand_thumb_1_joint':.6,'right_hand_thumb_1_joint':-.6,
              'left_hand_thumb_2_joint':1.2,'right_hand_thumb_2_joint':-1.2}
        for name,value in safe.items():q[0,list(task.robot.dof_names).index(name)]=value
        task.robot.set_dof_positions(q);task.robot.set_dof_position_targets(q)
        report['scene_adjustments']={'mechanisms':'Fixed anchor roots with passive moving children',
            'common_home_pose':safe,'robot_mount_position':list(stage.GetPrimAtPath('/World/Robot/TaskBaseAnchor').GetAttribute('physics:localPos0').Get()),'table_dimensions_m':list(stage.GetPrimAtPath('/World/Table/Top').GetAttribute('xformOp:scale').Get()),'scoring':'Unchanged upstream evaluator'}
        report['scene_adjustments']['case_wall_top_m']=.792
        report['scene_adjustments']['closed_lid_underside_m']=.794
        report['scene_adjustments']['case_wall_change']='Height 0.056 to 0.050 m, preserving bottom z=0.742 m; removes 4 mm lid-wall intersection and leaves 2 mm clearance'
        report['scene_adjustments']['bolt_guide_change']='Length Y 0.130 to 0.100 m, center Y -0.215 to -0.230 m; front edge, width and height preserved; rear edge clears lid sweep by 10 mm'
        report['fixture_dof_names']={path:list(art.dof_names) for path,art in task.fixture_articulations.items()}
        if any(len(names)!=1 for names in report['fixture_dof_names'].values()):
            raise RuntimeError('Passive fixture must expose exactly one DOF')
        settings = carb.settings.get_settings()
        settings.set_bool("/app/player/playSimulations", False)
        home_contacts = []
        for i in range(60):
            global_contacts.begin("home_settling", i - 60)
            SimulationManager.step()
            if i >= 50:
                home_contacts.extend(e for e in global_contacts.current if e["impulse_Ns"] > 1e-6)
        task.start_time=SimulationManager.get_simulation_time();task.start_step=SimulationManager.get_num_physics_steps()
        task.record_step(0.)
        task.initial_state=copy.deepcopy(task.trace[0])
        task.paths={c.get("link_path",c["prim_path"]):n for n,c in {**config["objects"],**config["fixtures"]}.items()}
        report["initial_state"] = copy.deepcopy(task.initial_state)
        report["initial_state_sha256"] = hashlib.sha256(json.dumps(task.initial_state, sort_keys=True).encode()).hexdigest()
        names = list(task.robot.dof_names)
        link_paths = list(task.robot.link_paths[0])
        class NativeArticulationLinks:
            def get_world_poses(self):
                data=as_array(task.robot._physics_articulation_view.get_link_transforms())[0]
                return data[:,:3].copy(),data[:,[6,3,4,5]].copy()
        links = NativeArticulationLinks()
        units = float(UsdGeom.GetStageMetersPerUnit(stage))
        sample = robot_sample(task.robot, links, units)
        from tasks.stamp_press_operation._support.kinematics import USDJointKinematics
        kinematic_check=USDJointKinematics(stage)
        torso_index=link_paths.index('/World/Robot/torso_link')
        predicted=kinematic_check.fk(dict(zip(names,sample['joint_positions_rad'])),'/World/Robot/torso_link')[:3,3]
        torso_error=float(np.linalg.norm(predicted-sample['link_positions_m'][torso_index]))
        report['native_link_validation']={'torso_fk_error_m':torso_error,'torso_position_m':sample['link_positions_m'][torso_index].tolist(),'source':'PhysX articulation get_link_transforms in articulation link_paths order'}
        if torso_error>.01:raise RuntimeError('Native robot link pose disagrees with joint kinematics')
        initial_q = sample["joint_positions_rad"].copy()
        targets = dict(zip(names, initial_q.tolist()))
        limits = [as_array(v)[0].copy() for v in task.robot.get_dof_limits()]
        camera_config = copy.deepcopy(config)
        camera_config["preview_camera"]["target"] = [0, -.04, .86]
        camera_info = configure_camera(stage, SimpleNamespace(camera=None, camera_view="head", width=640, height=480),
                                      camera_config, link_paths, sample, units)
        ego = CameraCapture(stage, camera_info["prim_path"], ego_size)
        depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        depth_annotator.attach(ego.product)
        third_path = "/World/Cameras/AstraPersonaVideo"
        view = UsdGeom.Camera.Define(stage, third_path)
        eye, target = (2.3, -2.8, 1.9), (.0, .15, .95)
        view.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        view.CreateFocalLengthAttr(28.)
        view.CreateHorizontalApertureAttr(30.)
        view.CreateVerticalApertureAttr(30. * view_size[1] / view_size[0])
        view.CreateClippingRangeAttr(Gf.Vec2f(.03, 100.))
        camera = CameraCapture(stage, third_path, view_size)
        app.reset_render_settings()
        settings.set("/rtx/rendermode", "RealTimePathTracing")
        settings.set_int("/rtx/post/aa/op", 4)
        settings.set_bool("/rtx-transient/dlssg/enabled", False)
        settings.set_bool("/rtx/hydra/supportMultiTickRate", True)
        compositor = RobotVideoCompositor(size=video_size, model_label=("Calibrated controller diagnostic (no model)" if args.diagnostic_pixel is not None else "Astra plan + calibrated mechanism skills"),
                                         task_label=f"Task {config['task_id']} / Persona {args.persona}")
        camera_log = (out / "camera_timing.jsonl").open("w")

        def capture_rgb(product, step):
            rgb, timing = product.capture(SimulationManager, step, dt)
            camera_log.write(json.dumps({"camera": "head" if product is ego else ("portrait" if product is portrait else "third_person"), **timing}) + "\n")
            return rgb, timing

        def capture_sensors(step):
            rgb, timing = capture_rgb(ego, step)
            depth = np.asarray(depth_annotator.get_data()).copy()
            if depth.shape != (ego_size[1], ego_size[0]):
                raise RuntimeError(f"Unexpected depth shape {depth.shape}")
            measured = robot_sample(task.robot, links, units)
            world, parent = camera_world_transform(stage, camera_info["prim_path"], link_paths, measured, units)
            # Gf uses row vectors; OpenCV uses columns and +Y down / +Z forward.
            optical = np.asarray(world, dtype=float).T @ np.diag([1., -1., -1., 1.])
            optical[:3, 3] *= units
            cam = UsdGeom.Camera(stage.GetPrimAtPath(camera_info["prim_path"]))
            intrinsics = {"fx": ego_size[0] * cam.GetFocalLengthAttr().Get() / cam.GetHorizontalApertureAttr().Get(),
                          "fy": ego_size[1] * cam.GetFocalLengthAttr().Get() / cam.GetVerticalApertureAttr().Get(),
                          "cx": (ego_size[0] - 1) / 2, "cy": (ego_size[1] - 1) / 2}
            return rgb, depth, measured, {"intrinsics": intrinsics, "camera_world_opencv": optical.tolist(),
                "depth_units": "meters", "depth_type": "distance_to_image_plane", "native_link": parent, **timing}

        # The first RTX texture transfer may be empty during product startup.
        # Retry only this initialization case; clock/freshness failures remain fatal.
        for attempt in range(12):
            try:
                capture_rgb(camera, 0)
                capture_rgb(ego, 0)
                break
            except RuntimeError as error:
                if "empty or unexpected image: (0,)" not in str(error) or attempt == 11:
                    raise
        for _ in range(3):
            capture_rgb(camera, 0)
        rgb, depth, measured, calibration = capture_sensors(0)
        third, _ = capture_rgb(camera, 0)
        if min(float(rgb.std()), float(third.std())) < 5:
            raise RuntimeError("Blank rendered camera input")
        Image.fromarray(rgb).save(out / "initial_robot_camera.png")
        np.save(out / "initial_depth_m.npy", depth)
        atomic_json(out / "initial_camera.json", calibration)
        report["camera"] = {"head": camera_info, "initial_calibration": calibration, "third_person_eye": eye,
                            "third_person_target": target, "robot_camera_resolution": ego_size}
        first = compositor.compose(third_person=Image.fromarray(third), inference_input=Image.fromarray(rgb),
            simulation_time_s=0., inference_count=0, input_time_s=0., command="Initial scene; awaiting first model decision",
            live_robot_view=Image.fromarray(rgb), live_time_s=0., instruction=compiled.instruction)
        first.save(out / "initial.png")
        print(json.dumps({"event": "preview_ready", "path": str(out / "initial.png")}), flush=True)
        if args.preview_only:
            report["status"], exit_code = "preview_only", 0
            return 0

        from scripts.interaction_plan_skills import validate_skill_action
        from scripts.case_rear_controller import CaseRearController as InteractionPlanController
        if args.diagnostic_pixel is None:
            worker_log = (out / "astra_worker.log").open("w")
            worker = subprocess.Popen([str(args.worker_python), str(ROOT / "scripts/codex_interaction_plan_worker.py"),
                "--exchange-dir", str(exchange), "--base-url", args.base_url, "--api-key-env", args.api_key_env,
                "--timeout", str(args.response_timeout), "--api-timeout", str(args.response_timeout), "--max-retries", "0"],
                cwd=ROOT, env=model_environment(), stdout=worker_log, stderr=subprocess.STDOUT, start_new_session=True)
        video_path = out / f"task{config['task_id']}_astra_{args.persona}.mp4"
        if not args.no_video:
            encoder_log = (out / "ffmpeg.log").open("w")
            encoder = subprocess.Popen([str(args.ffmpeg), "-hide_banner", "-loglevel", "warning", "-y",
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "1920x1080", "-framerate", str(fps),
                "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-threads", "2", str(video_path)], stdin=subprocess.PIPE, stderr=encoder_log)
        initial_step = int(SimulationManager.get_num_physics_steps())
        initial_time = float(SimulationManager.get_simulation_time())
        step = decision_count = frame_count = 0
        policy_done, previous_status = False, None
        controller = None
        wait_until = None
        submitted, input_time = rgb.copy(), 0.
        intent, phase = "Awaiting visual decision", "initial"
        unintended = []
        last_logged_phase=None
        q_rows, target_rows, frame_times = [], [], []
        while step < steps:
            if controller is None and wait_until is None and not policy_done:
                if decision_count >= args.max_decisions:
                    raise RuntimeError("Model decision budget exhausted before finish")
                rgb, depth, measured, calibration = capture_sensors(step)
                obs = observations / f"{decision_count:03d}"
                obs.mkdir()
                np.savez_compressed(obs / "sensors.npz", rgb=rgb, joint_names=np.asarray(names),
                    joint_positions_rad=measured["joint_positions_rad"][None],
                    joint_velocities_rad_s=measured["joint_velocities_rad_s"][None], time_s=np.asarray([step * dt]))
                np.save(obs / "depth_m.npy", depth)
                atomic_json(obs / "camera.json", calibration)
                Image.fromarray(rgb).save(obs / "robot_camera.png")
                submitted, input_time = rgb.copy(), step * dt
                if args.diagnostic_pixel is not None:
                    action = {"observation_summary":"Explicit no-model controller diagnostic", "intent":"Execute explicit mechanism diagnostic", "skill":"execute_plan",
                        "plan":json.loads(args.diagnostic_plan)}
                    if decision_count:action.update(skill="finish",plan=[],intent="Diagnostic complete")
                    validate_skill_action(action, *ego_size)
                    response = {"action": action, "diagnostic_only": True}
                else:
                    request_id = uuid.uuid4().hex
                    response_path = exchange / f"response_{decision_count:03d}.json"
                    request = {"schema_version": "1.0", "status": "ready", "request_id": request_id,
                        "instruction": compiled.instruction, "observation_npz": str(obs / "sensors.npz"),
                        "response_path": str(response_path)}
                    if previous_status is not None:
                        request["previous_skill_status"] = previous_status
                    atomic_json(exchange / f"request_{decision_count:03d}.json", request)
                    print(json.dumps({"event": "astra_request", "index": decision_count, "time_s": step * dt}), flush=True)
                    deadline = time.monotonic() + args.response_timeout
                    while not response_path.exists():
                        if worker.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError("Astra worker exited or timed out; see worker artifacts")
                        time.sleep(.1)
                    response = load_json(response_path.read_bytes())
                    if response.get("status") != "ok" or response.get("request_id") != request_id:
                        raise RuntimeError("Astra response failed validation; see worker artifacts")
                    action = validate_skill_action(response["action"], *ego_size)
                    report["inference_calls"].append(response)
                decision_count += 1
                intent = action["intent"]
                print(json.dumps({"event": "decision", "action": action}), flush=True)
                if action["skill"] == "finish":
                    policy_done, phase = True, "model_finished"
                    finished_step=step
                else:
                    controller = InteractionPlanController(stage,task.robot,config,action)
                    report["skills"].append({"decision_index":decision_count-1,"time_s":step*dt,"model_action":action,"controller":controller.metadata})
                    atomic_json(out / "report.json", report)

            command = controller.step(task.trace[-1], dt) if controller is not None else {"joint_targets_rad": targets, "phase": phase, "done": False}
            targets.update(command["joint_targets_rad"])
            phase = command["phase"]
            if phase!=last_logged_phase:
                print(json.dumps({"event":"motor_phase","phase":phase,"time_s":step*dt}),flush=True)
                last_logged_phase=phase
            for name, value in targets.items():
                index = names.index(name)
                if not math.isfinite(value) or not limits[0][index] - .001 <= value <= limits[1][index] + .001:
                    raise RuntimeError("Joint drive target outside live limits")
            task.before_step(dt)
            global_contacts.begin(phase, step)
            task.apply_joint_targets(targets)
            SimulationManager.step()
            task.record_step(dt)
            task.trace[-1].update(phase=phase, joint_targets_rad=dict(targets))
            step += 1
            unintended.extend(e for e in global_contacts.current if e["impulse_Ns"] > 1e-6 and not any(actor in task.paths for actor in e["actors"]))
            if wait_until is not None and step >= wait_until:
                report["skills"][-1]["completed_time_s"] = step * dt
                wait_until, previous_status = None, "executed"
            if controller is not None and command["done"]:
                report["skills"][-1]["completed_time_s"] = step * dt
                controller, previous_status = None, "executed"
            if step % steps_per_frame == 0:
                q_rows.append(as_array(task.robot.get_dof_positions())[0].copy())
                target_rows.append([targets[name] for name in names])
                frame_times.append(step * dt)
                if not args.no_video or step == steps or policy_done:
                    rgb, _ = capture_rgb(ego, step)
                    third, _ = capture_rgb(camera, step)
                    final = compositor.compose(third_person=Image.fromarray(third), inference_input=Image.fromarray(submitted),
                        simulation_time_s=step * dt, inference_count=len(report["inference_calls"]), input_time_s=input_time,
                        command=intent, live_robot_view=Image.fromarray(rgb), live_time_s=step * dt,
                        instruction=compiled.instruction, status=f"{phase} | Calibrated native contact controller | Native evaluation after episode")
                    if encoder:
                        encoder.stdin.write(final.tobytes())
                    if step % round(2 / dt) == 0:
                        final.save(out / f"frame_{step:04d}.jpg", quality=92)
                frame_count += 1
                if policy_done and step-finished_step>=round(2/dt):break

        report["maximum_horizon_steps"]=steps
        steps=step;report["steps"]=steps
        actual_steps = int(SimulationManager.get_num_physics_steps()) - initial_step
        actual_time = float(SimulationManager.get_simulation_time()) - initial_time
        if actual_steps != steps or abs(actual_time - steps * dt) > 1e-5:
            raise RuntimeError("Physics clock does not match dense recorded history")
        result = task.logic.score_trace(task.trace,task.contacts,args.persona)
        wrong = task.logic.score_trace(task.trace,task.contacts,"B" if args.persona == "A" else "A")
        checks = {"exact_physics_clock": True, "no_unintended_robot_contacts": not unintended,
            "initial_home_clear_of_contacts": not home_contacts, "source_files_unchanged": source_hashes() == report["source_sha256"],
            "native_contact_capture": not task.contact_errors,
            "opposite_persona_fails": not wrong["success"], "model_reported_finish": policy_done,
            "physical_skill_executed": any(s["model_action"]["skill"] == "execute_plan" for s in report["skills"]) and all("completed_time_s" in s for s in report["skills"])}
        report.update(status="ok", success=bool(result["success"] and all(checks.values())), evaluation=result,
            wrong_persona_evaluation=wrong, runtime_checks=checks, physical_contacts={"events":len(task.contacts),"errors":task.contact_errors},
            unintended_robot_contacts=unintended, seed=0,
            model_reported_done=policy_done,
            inference_call_count=len(report["inference_calls"]), measured_joint_excursion_rad=dict(zip(names, np.ptp(np.vstack([initial_q, *q_rows]),axis=0).tolist())))
        write_gzip(out / "trace.json.gz", task.trace)
        write_gzip(out / "contact_events.json.gz", global_contacts.events)
        write_gzip(out / "native_contacts.json.gz", task.contacts)
        np.savez_compressed(out / "robot_motion.npz", joint_names=np.asarray(names), time_s=np.asarray(frame_times),
                            joint_positions_rad=np.asarray(q_rows), commanded_joint_targets_rad=np.asarray(target_rows))
        final.save(out / "final.png")
        Image.fromarray(rgb).save(out / "final_robot_camera.png")
        if encoder:
            encoder.stdin.close()
            if encoder.wait(timeout=60):
                raise RuntimeError("Video encoder failed")
            encoder = None
            report["video"].update(path=str(video_path), frame_count=frame_count,
                                    duration_s=frame_count / fps, sha256=sha(video_path))
        print(json.dumps({"event": "completed", "success": report["success"], "evaluation": result,
                          "runtime_checks": checks}), flush=True)
        exit_code = 0
        return 0
    except Exception as error:
        report.update(status="error", error_type=type(error).__name__, error=str(error))
        print(json.dumps({"event": "error", "type": type(error).__name__, "message": str(error)}), flush=True)
        if task is not None and task.trace:
            write_gzip(out / "trace.json.gz", task.trace)
            write_gzip(out / "native_contacts.json.gz", task.contacts)
            write_gzip(out / "contact_events.json.gz", global_contacts.events)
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
        for stream in (worker_log, encoder_log, camera_log):
            if stream is not None:
                stream.close()
        report["wall_elapsed_s"] = time.monotonic() - started
        atomic_json(out / "report.json", report)
        if depth_annotator is not None:
            depth_annotator.detach()
        for product in (ego, camera, portrait):
            if product is not None:
                product.close()
        if task is not None:
            task.close()
        if global_contacts is not None:
            global_contacts.subscription = None
        if app is not None:
            app.close(exit_code=exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
