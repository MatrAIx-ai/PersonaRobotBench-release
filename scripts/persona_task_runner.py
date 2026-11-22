"""Shared Isaac Sim inspector, physical policy runner, and example-layout viewer."""
import argparse
import importlib
import json
from pathlib import Path
from scripts.background_paths import scene_path


def render_without_physics(app, rendering_manager=None):
    """Refresh cameras/UI without an additional, unrecorded physics step."""
    if rendering_manager is not None:
        rendering_manager.render()
        return
    import carb.settings

    settings = carb.settings.get_settings()
    key = "/app/player/playSimulations"
    previous = settings.get_as_bool(key)
    try:
        settings.set_bool(key, False)
        app.update()
    finally:
        settings.set_bool(key, previous)


class _PublicCameraStreams:
    """RGB-only fallback for legacy task adapters without a camera API.

    Kept outside task packages. Rendering must not advance the physics clock or
    bypass task-owned trace/contact recorders.
    """
    def __init__(self, stage, paths, resolution):
        import omni.replicator.core as rep
        from pxr import UsdGeom

        if any(not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera) for path in paths):
            raise ValueError("Unknown camera in --cameras; choose an existing camera prim for this task")
        rep.orchestrator.set_capture_on_play(False)
        self.products, self.annotators = [], {}
        for path in paths:
            product = rep.create.render_product(path, tuple(resolution))
            self.products.append(product)
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            self.annotators[path.rsplit("/", 1)[-1].lower()] = annotator

    def capture(self, time_s):
        import carb.settings
        import numpy as np
        import omni.replicator.core as rep
        from isaacsim.core.simulation_manager import SimulationManager

        settings = carb.settings.get_settings()
        key = "/app/player/playSimulations"
        previous = settings.get_as_bool(key)
        before = SimulationManager.get_num_physics_steps()
        clock = SimulationManager.get_simulation_time()
        try:
            settings.set_bool(key, False)
            rep.orchestrator.step(delta_time=0., rt_subframes=1, pause_timeline=False, wait_for_render=True)
        finally:
            settings.set_bool(key, previous)
        if SimulationManager.get_num_physics_steps() != before or abs(SimulationManager.get_simulation_time() - clock) > 1e-9:
            raise RuntimeError("Public camera capture advanced the physics clock")
        frames = {}
        for name, annotator in self.annotators.items():
            data = np.asarray(annotator.get_data())
            if data.ndim != 3 or data.shape[2] < 3 or not data.size:
                raise RuntimeError("No RGB frame for " + name + "; check --cameras and renderer setup")
            frames[name] = data[..., :3].astype(np.uint8).copy()
        return frames, {name: {"time_s": time_s} for name in frames}

    def close(self):
        for annotator in self.annotators.values():
            annotator.detach()
        for product in self.products:
            product.destroy()


def _task_observation(task, camera_streams=None, time_s=0.):
    observation = task.observations()
    if camera_streams is not None:
        observation["cameras"], observation["camera_metadata"] = camera_streams.capture(time_s)
    return observation


def main(argv=None, *, preflight_only=False):
    from task_logic import ROOT, CONFIG, PERSONAS

    parser = argparse.ArgumentParser(description=__doc__)
    personas = tuple(PERSONAS)
    parser.add_argument("--persona", choices=personas, default=personas[0])
    parser.add_argument("--mode", choices=["inspect", "reference", "simulate"], default="inspect")
    parser.add_argument("--policy", help="Importable module:factory returning step(observation,dt)")
    parser.add_argument("--instruction-file", help="Compiled persona_bridge JSON; policy receives PublicPolicyContext and sensor-only observations")
    parser.add_argument("--steps", type=int, help="Update/physics-step limit; inspect/reference stay open if omitted")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gpu", type=int, help="Use one physical GPU index for rendering and physics")
    parser.add_argument("--free-base", action="store_true")
    parser.add_argument("--home", action="store_true", help="Load the furnished background for this task")
    parser.add_argument(
        "--initial-layout",
        choices=["initial", *personas],
        default="initial",
        help="Debug physics fixture: start from a reference layout; no manipulation demonstration",
    )
    parser.add_argument("--report")
    parser.add_argument("--capture", help="Directory for an RGB screenshot of the overview camera")
    parser.add_argument("--cameras", help="Comma-separated camera prim paths streamed into policy observations")
    parser.add_argument("--camera-resolution", default="640x400")
    args = parser.parse_args(argv)
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.headless and args.steps is None:
        parser.error("--headless requires --steps")
    if args.policy and args.mode != "simulate":
        parser.error("--policy requires --mode simulate")
    compiled = None
    camera_paths = None
    if args.instruction_file:
        from persona_bridge.runtime import (
            InstructionContractError, PublicPolicyContext, build_public_observation,
            create_public_policy, load_compiled_instruction, validate_public_options,
        )
        from scripts.task_registry import ALL_TASKS

        registered = [number for number, _, folder in ALL_TASKS if folder == ROOT.name]
        if len(registered) != 1:
            parser.error("--instruction-file requires one registered task matching this package")
        task_id = registered[0]
        try:
            camera_paths = validate_public_options(mode=args.mode, policy=args.policy,
                                                  cameras=args.cameras, initial_layout=args.initial_layout)
            compiled = load_compiled_instruction(args.instruction_file, task_id=task_id,
                                                 folder=ROOT.name, persona=args.persona,
                                                 config_instruction=CONFIG["instruction"])
        except InstructionContractError as error:
            parser.error(str(error))
    resolution = None
    if args.cameras:
        try:
            width, height = (int(value) for value in args.camera_resolution.lower().split("x"))
        except ValueError:
            parser.error("--camera-resolution must use WIDTHxHEIGHT")
        if min(width, height) < 1:
            parser.error("--camera-resolution values must be positive")
        resolution = (width, height)
    try:
        scene = scene_path(ROOT, args.initial_layout, home=args.home, scene_name=CONFIG.get("scene_name", ROOT.name))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if preflight_only:
        if compiled is None:
            parser.error("Preflight requires --instruction-file")
        return compiled.report()

    from isaacsim import SimulationApp

    app_config = {"headless": args.headless, "width": 1280, "height": 800}
    if args.gpu is not None:
        app_config.update(active_gpu=args.gpu, physics_gpu=args.gpu,
                          multi_gpu=False, max_gpu_count=1)
    app = SimulationApp(app_config)
    public_camera_streams = None
    try:
        import omni.usd
        import omni.timeline
        from pxr import Usd, UsdPhysics

        context = omni.usd.get_context()
        if not context.open_stage(str(scene)):
            raise RuntimeError("Unable to open " + str(scene))
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if args.free_base:
            stage.GetPrimAtPath("/World/Robot/TaskBaseAnchor").SetActive(False)
            UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/World/Robot/pelvis"))
        if args.mode == "reference":
            from build_scene import apply_reference

            apply_reference(stage, args.persona)
            print("REFERENCE LAYOUT: direct placement; this is not robot execution.", flush=True)
        for _ in range(20):
            app.update()
        robot = stage.GetPrimAtPath("/World/Robot")
        joints = [prim for prim in Usd.PrimRange(robot) if prim.IsA(UsdPhysics.RevoluteJoint)]
        if len(joints) != 43:
            raise RuntimeError(f"Expected 43 G1 revolute joints, found {len(joints)}")
        if not args.headless:
            from omni.kit.viewport.utility import get_active_viewport

            viewport = get_active_viewport()
            if viewport:
                viewport.camera_path = "/World/Cameras/Overview"
        print("Loaded", CONFIG.get("title", ROOT.name), "with G1 and 43 joints", flush=True)
        print("Instruction:", CONFIG["instruction"], "Persona:", args.persona, flush=True)

        if args.mode == "simulate":
            task_module = importlib.import_module("isaac_task")
            task_class = getattr(task_module, "PersonalizedTask", None)
            if task_class is None and compiled is not None and ROOT.name == "shared_desk":
                task_class = task_module.SharedDeskTask
            if task_class is None:
                raise RuntimeError("Task package has no supported robot adapter")
            from isaacsim.core.simulation_manager import SimulationManager
            try:
                from isaacsim.core.rendering_manager import RenderingManager
            except ImportError:
                RenderingManager = None

            task = task_class(args.persona)
            # Task 1's original standalone runner explicitly uses 120 Hz.
            dt = CONFIG.get("physics_dt", 1 / 120) if compiled is not None else CONFIG["physics_dt"]
            if hasattr(SimulationManager, "setup_simulation"):
                SimulationManager.setup_simulation(dt=dt, device="cpu")
            else:
                SimulationManager.set_physics_sim_device("cpu")
                SimulationManager.set_physics_dt(dt)
                SimulationManager.initialize_physics()
            omni.timeline.get_timeline_interface().play()
            # One app update processes the play event, so articulation tensor views become valid
            # (Isaac Sim 6.0.0.1; rendering alone does not). This is before reset and recording.
            app.update()
            for _ in range(5):
                SimulationManager.step()
                render_without_physics(app, RenderingManager)
            if compiled is not None and ROOT.name == "shared_desk":
                task.reset()
            else:
                task.reset(reset_objects=args.initial_layout == "initial")
            if args.cameras:
                paths = camera_paths or [path.strip() for path in args.cameras.split(",") if path.strip()]
                if compiled is not None and not callable(getattr(task, "enable_cameras", None)):
                    public_camera_streams = _PublicCameraStreams(stage, paths, resolution)
                else:
                    task.enable_cameras(paths, resolution)
                for _ in range(3):
                    render_without_physics(app, RenderingManager)
            initial_observation = _task_observation(task, public_camera_streams)
            if compiled is not None:
                camera_names = tuple(path.rsplit("/", 1)[-1].lower() for path in camera_paths)
                initial_public = build_public_observation(initial_observation, compiled, time_s=0., camera_names=camera_names)
                policy_context = PublicPolicyContext(task_id=task_id, folder=ROOT.name,
                                                     instruction=compiled.instruction,
                                                     joint_names=tuple(initial_public["robot"]["joint_names"]),
                                                     physics_dt=dt)
            initial_observation.pop("cameras", None)
            # Record from simulator state, independently of whether a policy is active.
            # The callback is optional so existing stateless task adapters still work.
            record_step = getattr(task, "record_step", None)
            if record_step is not None:
                record_step(0.0)
            print("Physics initialized; policy observations available", flush=True)
            policy = None
            if args.policy:
                module, factory = args.policy.split(":", 1)
                policy_factory = getattr(importlib.import_module(module), factory)
                policy = create_public_policy(policy_factory, policy_context) if compiled is not None else policy_factory(task)
            done = False
            steps = 0
            before_step = getattr(task, "before_step", None)
            while app.is_running() and (args.steps is None or steps < args.steps):
                if policy and not done:
                    observation = _task_observation(task, public_camera_streams, steps * dt)
                    if compiled is not None:
                        observation = build_public_observation(observation, compiled, time_s=steps * dt,
                                                               camera_names=camera_names)
                    action = policy.step(observation, dt) or {}
                    task.apply_joint_targets(action.get("joint_targets_rad", {}))
                    done = bool(action.get("done", False))
                if before_step is not None:
                    before_step(dt)
                SimulationManager.step()
                render_without_physics(app, RenderingManager)
                steps += 1
                if record_step is not None:
                    record_step(dt)
            result = task.score()
            if args.cameras:
                final_frames = _task_observation(task, public_camera_streams, steps * dt).get("cameras", {})
                result["camera_streams"] = {
                    name: (list(frame.shape) if frame is not None else None)
                    for name, frame in final_frames.items()
                }
                if args.report:
                    from PIL import Image
                    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
                    for name, frame in final_frames.items():
                        if frame is not None:
                            report_path = Path(args.report)
                            Image.fromarray(frame).save(report_path.with_name(report_path.stem + f"_{name}.png"))
            result.update({
                "mode": "simulate",
                "initial_layout": args.initial_layout,
                "policy": args.policy,
                "policy_done": done,
                "physics_steps": steps,
                "initial_object_state": initial_observation["objects"],
                "initial_robot": initial_observation["robot"],
                "final_robot": task.observations()["robot"],
                "runtime_check": "Physics and policy execution; task-specific scoring and available measured evidence determine success.",
                "progress": result.get("metrics", {}).get("progress"),
            })
            if compiled is not None:
                result["persona_bridge"] = compiled.report()
            if hasattr(policy, "joint"):
                name = policy.joint
                index = result["final_robot"]["joint_names"].index(name)
                actual = result["final_robot"]["joint_positions_rad"][index]
                result["action_check"] = {
                    "joint": name,
                    "initial_rad": policy.initial,
                    "target_rad": policy.target,
                    "actual_rad": actual,
                    "moved": abs(actual - policy.initial) > 0.025,
                    "target_error_rad": abs(actual - policy.target),
                }
            if args.report:
                Path(args.report).parent.mkdir(parents=True, exist_ok=True)
                Path(args.report).write_text(json.dumps(result, indent=2) + "\n")
            omitted = ("initial_robot", "final_robot", "initial_object_state", "final_object_state")
            print(json.dumps({key: value for key, value in result.items() if key not in omitted}, indent=2), flush=True)
            omni.timeline.get_timeline_interface().pause()
        else:
            count = 0
            while app.is_running() and (args.steps is None or count < args.steps):
                app.update()
                count += 1

        if args.capture:
            import omni.replicator.core as rep

            writer = rep.WriterRegistry.get("BasicWriter")
            writer.initialize(output_dir=str(Path(args.capture).resolve()), rgb=True)
            product = rep.create.render_product("/World/Cameras/Overview", (1280, 800))
            writer.attach(product)
            rep.orchestrator.step(rt_subframes=4, pause_timeline=True)
            rep.orchestrator.wait_until_complete()
            writer.detach()
            product.destroy()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        try:
            if public_camera_streams is not None:
                public_camera_streams.close()
        finally:
            app.close()
