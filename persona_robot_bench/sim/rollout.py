"""Roll out benchmark episodes in Isaac Sim 6.0 and save recordings + scores.

    bash scripts/isaac_python.sh -m persona_robot_bench.sim.rollout \\
        --task handover --personas A B --seeds 0-4 --policy expert --cameras head,overview --out runs/expert

Training demonstrations: `--split train --trials 50` runs the first 50 train-split seeds.

Writes <out>/<task>/<episode_id>/episode.npz (or .h5), one MP4 per camera
and result.json per episode. Add --home to use the furnished home view
(same physics). --skip-driver-check lets the RTX renderer start on R570
drivers older than 570.158 (Isaac Sim 6.0 refuses them by default).
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path


def seeds(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def disable_self_collision(stage):
    """The G1 scenes switch self-collision off on the pelvis, but the articulation root is
    the base anchor, where PhysX reads the setting; with it on, a folded hand pushes against
    the thighs when crouching and the wrist (5 N m) cannot hold its target. Session layer only."""
    from pxr import PhysxSchema, Usd, UsdPhysics
    robot = stage.GetPrimAtPath("/World/Robot")
    for prim in Usd.PrimRange(robot) if robot else []:
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)


def simulation_gpu_config(gpu):
    """Vulkan keeps physical indices; CUDA renumbers a numeric visibility mask."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    visible = [value.strip() for value in visible]
    physics_gpu = gpu
    if visible and all(value.isdigit() for value in visible):
        if str(gpu) not in visible:
            raise ValueError(f"GPU {gpu} is excluded by CUDA_VISIBLE_DEVICES")
        physics_gpu = visible.index(str(gpu))
    return dict(active_gpu=gpu, physics_gpu=physics_gpu, multi_gpu=False, max_gpu_count=1)


def simulation_app_config(headless, cameras, gpu=None, cpu_threads=4):
    config = {"headless": headless, "width": 1280, "height": 800,
              "limit_cpu_threads": cpu_threads}
    if headless and not cameras:
        # No RGB is requested. Avoid creating/rendering an unused default
        # viewport (including its expensive RTX shader compilation).
        # Keep SimulationApp's initial stage: SimulationManager needs it to
        # register the authored physics scene when open_task replaces the stage.
        config.update(disable_viewport_updates=True)
    if gpu is not None:
        config.update(simulation_gpu_config(gpu))
    return config


def validate_physics_scene_registration(scene_paths, registered_dt, expected_dt):
    """Reject untracked scenes or mixed rates before any policy runs."""
    if (not scene_paths or set(scene_paths) != set(registered_dt)
            or any(not math.isclose(value, expected_dt, rel_tol=0., abs_tol=1e-12)
                   for value in registered_dt.values())):
        raise RuntimeError(f"Physics scene registration/rate mismatch: stage={sorted(scene_paths)}, "
                           f"registered_dt={registered_dt}, expected_dt={expected_dt}")


def open_task(app, task, render, home=False, cameras=None, camera_res="256x256"):
    """Open a task's robot scene in a running SimulationApp, start physics and return (scene path,
    IsaacBackend, CameraRig or None). `render()` renders a frame without stepping physics."""
    import omni.timeline
    import omni.usd
    from pxr import UsdPhysics
    from isaacsim.core.simulation_manager import SimulationManager

    from persona_robot_bench.sim.isaac_backend import IsaacBackend
    from persona_robot_bench.task_api import scene_path
    scene = scene_path(task.entry, task.config, home=home)
    context = omni.usd.get_context()
    if not context.open_stage(str(scene)):
        raise RuntimeError(f"Unable to open {scene}")
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if hasattr(task.native, "before_physics_setup"):
        task.native.before_physics_setup(stage)
    for _ in range(20):
        app.update()
    if hasattr(task.native, "isaac_adapter"):  # the benchmark adapter extends the package's own runtime
        PersonalizedTask = task.native.isaac_adapter
    else:
        sys.path.insert(0, str(task.root))
        for module in ("isaac_task", "task_logic"):
            sys.modules.pop(module, None)
        import isaac_task  # the task folder's own adapter
        sys.path.remove(str(task.root))
        PersonalizedTask = getattr(isaac_task, "PersonalizedTask", None) or isaac_task.SharedDeskTask
    dt = task.config.get("physics_dt", 1 / 120)
    adapter = PersonalizedTask(task.persona_ids()[0])
    rig = None
    if cameras:
        from persona_robot_bench.sim.cameras import CameraRig
        width, height = (int(v) for v in camera_res.lower().split("x"))
        rig = CameraRig(cameras, (width, height), render=render)
    if not getattr(task.native, "PRESERVE_AUTHORED_SELF_COLLISION", False):
        disable_self_collision(stage)
    SimulationManager.setup_simulation(dt=dt, device="cpu")
    validate_physics_scene_registration(
        [str(prim.GetPath()) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)],
        {scene.path: scene.get_dt() for scene in SimulationManager.get_physics_scenes()}, dt)
    omni.timeline.get_timeline_interface().play()
    for _ in range(5):
        SimulationManager.step()
        app.update()
    return scene, IsaacBackend(task, adapter, dt), rig


def main(argv=None):
    from persona_robot_bench.protocol import SPLITS, split_seeds  # simulator-free; fail before the slow launch
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, nargs="+")
    parser.add_argument("--personas", nargs="*")
    parser.add_argument("--seeds", help="e.g. 0-4,7 (default: the split's seeds, or 0)")
    parser.add_argument("--policy", default="expert")
    parser.add_argument("--conditioning", default="structured")
    parser.add_argument("--split", choices=list(SPLITS), help="protocol split label; seeds must belong to it")
    parser.add_argument("--trials", type=int, help="only the first N seeds")
    parser.add_argument("--out", default="runs/isaac")
    parser.add_argument("--home", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=4, help="limit simulator worker threads (default: 4)")
    parser.add_argument("--gpu", type=int, help="select one GPU for this simulator process")
    parser.add_argument("--format", default="npz", choices=("h5", "npz"))
    parser.add_argument("--cameras", default="", help="comma-separated: head, overview, topdown or prim paths")
    parser.add_argument("--camera-res", default="256x256")
    parser.add_argument("--skip-driver-check", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip episodes whose result.json exists (requeued jobs)")
    parser.add_argument("--controller-dir", help="file RPC spool for --policy external; model inference runs in a separate broker")
    parser.add_argument("--controller-model", default="gpt-6-astra")
    parser.add_argument("--controller-effort", default="ultra")
    parser.add_argument("--controller-timeout-s", type=float, default=900)
    parser.add_argument("--controller-max-requests", type=int, default=16)
    parser.add_argument("--controller-privileged", action="store_true",
                        help="explicitly expose reference goals and native geometry evaluation; recorded as privileged")
    parser.add_argument("--controller-allow-rear-approach", action="store_true",
                        help="external Task83/84 only: omit generated stance.max_y search bound; retain all physical collision checks")
    parser.add_argument("--max-actions", type=int, default=64)
    args = parser.parse_args(argv)
    if args.policy == "external" and not args.controller_dir:
        parser.error("--policy external requires --controller-dir")
    if args.controller_allow_rear_approach and args.policy != "external":
        parser.error("--controller-allow-rear-approach requires --policy external")
    if args.max_actions < 1 or args.controller_max_requests < 1:
        parser.error("--max-actions and --controller-max-requests must be positive")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if not 0 < args.controller_timeout_s < float("inf"):
        parser.error("--controller-timeout-s must be positive and finite")
    run_seeds = split_seeds(args.split, seeds(args.seeds) if args.seeds else None, args.trials)

    kit_args = ["--/rtx/verifyDriverVersion/enabled=false"] if args.skip_driver_check else []
    sys.argv = sys.argv[:1] + kit_args
    from isaacsim import SimulationApp
    from persona_robot_bench.sim.startup import preacquire_core_interfaces
    preacquire_core_interfaces()
    app = SimulationApp(simulation_app_config(args.headless, args.cameras, args.gpu, args.cpu_threads))
    try:
        import carb
        import omni.timeline

        from persona_robot_bench import load_task
        from persona_robot_bench.env import PersonaEnv
        from persona_robot_bench.experts import make_policy, run_episode

        settings = carb.settings.get_settings()

        def render():
            """Render one frame without stepping physics."""
            settings.set_bool("/app/player/playSimulations", False)
            app.update()
            settings.set_bool("/app/player/playSimulations", True)

        for task_name in args.task:
            task = load_task(task_name)
            camera_names = args.cameras.split(",") if args.cameras else None
            scene, backend, cameras = open_task(app, task, render, home=args.home, cameras=camera_names,
                                                camera_res=args.camera_res)
            root = task.root
            adapter = backend.adapter
            env = PersonaEnv(task, backend, track="skill", cameras=cameras)
            out = Path(args.out) / task.key
            for persona in args.personas or task.persona_ids():
                for seed in run_seeds:
                    done = out / f"{task.key}-{persona}-{args.conditioning}-skill-{args.policy}-s{seed:04d}" / "result.json"
                    if args.resume and done.exists():
                        continue
                    adapter.reset(persona)
                    started = time.time()
                    try:
                        if args.policy == "external":
                            from persona_robot_bench.external_controller import FileSkillController, run_external_episode
                            controller = FileSkillController(
                                task, persona, args.controller_dir, done.parent.name,
                                model=args.controller_model, reasoning_effort=args.controller_effort,
                                timeout_s=args.controller_timeout_s, privileged=args.controller_privileged,
                                max_requests=args.controller_max_requests,
                                allow_rear_approach=args.controller_allow_rear_approach)
                            episode = run_external_episode(env, controller, persona, seed, args.conditioning,
                                                           args.split, args.policy, max_actions=args.max_actions)
                        else:
                            policy = make_policy(args.policy, task, persona)
                            episode = run_episode(env, policy, persona, seed, args.conditioning, args.split,
                                                  args.policy, max_actions=args.max_actions)
                    except Exception:
                        traceback.print_exc()
                        continue
                    folder = out / episode.meta["episode_id"].replace("-skill-", f"-skill-{args.policy}-")
                    episode.meta.update(scene=str(scene.relative_to(root.parents[1])), wall_time_s=time.time() - started)
                    episode.save(folder / f"episode.{args.format}")
                    result = dict(episode.outcome, wall_time_s=time.time() - started)
                    (folder / "result.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
                    o, x = result["outcome"], result["execution"]
                    print(json.dumps({"episode": episode.meta["episode_id"], "personalized_success": o["personalized_success"],
                                      "failed": o["failed_checks"],
                                      "process_failed": [k for k, v in result["process"]["checks"].items() if not v],
                                      "skills_failed": [s["action"]["skill"] + ": " + s["result"].get("reason", "")
                                                        for s in episode.meta["skills"] if s["result"]["status"] != "ok"],
                                      "execution": {k: v for k, v in x.items() if k != "checks"},
                                      "execution_failed": [k for k, v in x["checks"].items() if not v],
                                      "cameras": episode.meta.get("videos", {}),
                                      "sim_s": round(episode.duration(), 1), "wall_s": round(time.time() - started, 1)},
                                     default=float), flush=True)
            omni.timeline.get_timeline_interface().stop()
    except BaseException:
        traceback.print_exc()  # Kit's fast shutdown would otherwise swallow it
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
