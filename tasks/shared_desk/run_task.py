"""Isaac Sim 6.0 standalone loader and policy runner.

Run with the Isaac Sim python.sh/python.bat, not the local preview venv.
"""
import argparse
import importlib
import json
import math
from pathlib import Path
import re
from task_logic import ROOT, CONFIG, read_config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", choices=["A", "B"], default="A")
    parser.add_argument("--mode", choices=["inspect", "simulate", "reference"], default="inspect")
    parser.add_argument("--robot-usd", help="Override the bundled G1 asset with a local robot USD")
    parser.add_argument("--base-link", default="pelvis", help="Base link name relative to /World/Robot")
    parser.add_argument("--free-base", action="store_true", help="Enable walking/balance for a policy that supports it")
    parser.add_argument("--home", action="store_true", help="Load the furnished home view with the bundled G1 robot")
    parser.add_argument("--policy", help="Python module:factory; factory(task) returns an object with step(observation, dt)")
    parser.add_argument("--steps", type=int, default=1800, help="Physics steps for simulate; app updates for inspect/reference")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--capture", help="Directory for an Isaac Sim RTX screenshot")
    parser.add_argument("--report", help="Write final score JSON to this file")
    parser.add_argument("--export-usd", help="Export a composed stage file to this path")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.home and args.robot_usd:
        parser.error("--robot-usd cannot be combined with --home; the home USD includes the bundled G1")
    if args.policy and args.mode != "simulate":
        parser.error("--policy requires --mode simulate")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless, "width": 1600, "height": 1000})
    try:
        import omni.usd
        import omni.timeline
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        import isaacsim.core.experimental.utils.stage as stage_utils
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.storage.native import get_assets_root_path
        stage_utils.open_stage(str(ROOT.parent.parent / "home_backgrounds" / "shared_desk_home_initial.usda"
                                   if args.home else ROOT / "scenes" / "shared_desk.usda"))
        stage = omni.usd.get_context().get_stage()
        # Work in the session layer so opening/resetting the task never rewrites the initial scene.
        stage.SetEditTarget(stage.GetSessionLayer())
        cfg = read_config("robot.json")
        bundled = ROOT / "assets/vendor/Isaac/Robots/Unitree/G1/g1.usd"
        if args.home:
            asset = str(bundled)
            robot = UsdGeom.Xform(stage.GetPrimAtPath("/World/Robot"))
            if not robot.GetPrim():
                raise RuntimeError("The furnished desk scene has no G1 robot")
            if args.free_base:
                stage.GetPrimAtPath("/World/Robot/TaskBaseAnchor").SetActive(False)
                UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/World/Robot/pelvis"))
            for _ in range(10):
                app.update()
        else:
            asset = str(Path(args.robot_usd).resolve()) if args.robot_usd else str(bundled) if bundled.exists() else (get_assets_root_path() or "")+cfg["asset_relative_path"]
            robot = UsdGeom.Xform.Define(stage, "/World/Robot")
            # Pre-author variants so the vendor's sensor payload is never requested.
            for name, value in (("left_hand", "ThreeFinger"), ("right_hand", "ThreeFinger"),
                                ("Physics", "PhysX"), ("Sensor", "None"), ("Thor", "None")):
                robot.GetPrim().GetVariantSets().AddVariantSet(name).SetVariantSelection(value)
            robot.GetPrim().GetReferences().AddReference(asset)
            mount = CONFIG["robot_mount"]
            q = mount["orientation_wxyz"]
            matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
            matrix.SetTranslateOnly(Gf.Vec3d(*mount["position"]))
            robot.MakeMatrixXform().Set(matrix)
            for _ in range(10):
                app.update()
            base = stage.GetPrimAtPath(f"/World/Robot/{args.base_link}")
            if not base or not base.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f"Robot base link {base.GetPath()} is missing or not a rigid body. Check --robot-usd / --base-link.")
            if not args.free_base:
                anchor = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/TaskBaseAnchor")
                anchor.CreateBody1Rel().SetTargets([base.GetPath()])
                base_world = UsdGeom.XformCache().GetLocalToWorldTransform(base)
                anchor.CreateLocalPos0Attr(Gf.Vec3f(*base_world.ExtractTranslation()))
                anchor.CreateLocalRot0Attr(Gf.Quatf(base_world.ExtractRotationQuat()))
                anchor.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
                anchor.CreateLocalRot1Attr(Gf.Quatf(1))
                # Root API on the world joint makes this a fixed-base articulation.
                for p in Usd.PrimRange(robot.GetPrim()):
                    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                        p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
        joints = [p for p in Usd.PrimRange(robot.GetPrim()) if p.IsA(UsdPhysics.RevoluteJoint)]
        hand_joints = [p.GetName() for p in joints if any(re.fullmatch(pattern, p.GetName()) for pattern in cfg["hand_joint_patterns"])]
        print(f"Loaded {asset}\nRevolute joints: {len(joints)}; hand joints: {hand_joints}")
        if not hand_joints:
            raise RuntimeError("No hand/gripper joints found. Supply a G1 USD with the ThreeFinger hands or your integrated gripper asset.")
        # Conservative home drive targets; the vendor robot keeps its drive tuning.
        for p in joints:
            target = 0.0
            for pattern, value in cfg["home_joint_positions_rad"].items():
                if re.fullmatch(pattern, p.GetName()):
                    target = math.degrees(value)
            drive = UsdPhysics.DriveAPI(p, "angular")
            if drive:
                drive.GetTargetPositionAttr().Set(target)
        if args.mode == "reference":
            for name, pos in read_config("reference_goals.json")[args.persona].items():
                stage.GetPrimAtPath(CONFIG["objects"][name]["prim_path"]).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pos))
            print("REFERENCE PREVIEW: objects placed directly at sample goals; this is not robot execution.")
        if args.export_usd:
            stage.Export(str(Path(args.export_usd).resolve()))
        if not args.headless:
            from omni.kit.viewport.utility import get_active_viewport
            viewport = get_active_viewport()
            if viewport:
                viewport.camera_path = "/World/Cameras/Overview"
        if args.mode == "simulate":
            from isaac_task import SharedDeskTask
            task = SharedDeskTask(args.persona)
            SimulationManager.setup_simulation(dt=1/120, device="cpu")
            omni.timeline.get_timeline_interface().play()
            for _ in range(5):
                SimulationManager.step()
                app.update()
            task.reset()
            policy = None
            if args.policy:
                module, factory = args.policy.split(":", 1)
                policy = getattr(importlib.import_module(module), factory)(task)
            finished = False
            policy_actions_executed = 0
            policy_steps_executed = 0
            for _ in range(args.steps):
                if not app.is_running():
                    break
                if policy and not finished:
                    action = policy.step(task.observations(), 1/120) or {}
                    policy_steps_executed += 1
                    task.apply_joint_targets(action.get("joint_targets_rad", {}))
                    policy_actions_executed += bool(action.get("joint_targets_rad"))
                    finished = bool(action.get("done", False))
                SimulationManager.step()
                RenderingManager.render()
                app.update()
            result = task.score()
            result.update({"mode": "simulate", "policy": args.policy, "policy_done": finished,
                           "initial_layout": "initial", "policy_actions_executed": policy_actions_executed,
                           "final_object_state": task.object_state()})
            # Preserve the native predicates; qualify their evidence/provenance in the benchmark.
            result["policy_actions_executed"] = policy_actions_executed
            result["policy_steps_executed"] = policy_steps_executed
            repository_root = ROOT.parent.parent if ROOT.parent.name == "tasks" else ROOT.parent
            if (repository_root / "persona_robot_bench").is_dir():
                import sys
                sys.path.insert(0, str(repository_root))
                from persona_robot_bench.evaluation.synthetic_evaluator import wrap_synthetic_score
                result = wrap_synthetic_score(ROOT.name, result, persona=args.persona, root=repository_root)
            else:
                result["unified_evaluation"] = "unavailable_in_standalone_task_copy; native_score_preserved"
            print(json.dumps(result, indent=2))
            if args.report:
                Path(args.report).write_text(json.dumps(result, indent=2)+"\n")
            omni.timeline.get_timeline_interface().pause()
        else:
            for _ in range(args.steps):
                if not app.is_running():
                    break
                app.update()
        if args.capture:
            import omni.replicator.core as rep
            backend = rep.backends.get("DiskBackend")
            backend.initialize(output_dir=str(Path(args.capture).resolve()))
            writer = rep.WriterRegistry.get("BasicWriter")
            writer.initialize(backend=backend, rgb=True)
            rp = rep.create.render_product("/World/Cameras/Overview", (1600, 1000))
            writer.attach(rp)
            rep.orchestrator.step(rt_subframes=16, pause_timeline=True)
            rep.orchestrator.wait_until_complete()
            writer.detach()
            rp.destroy()
    finally:
        app.close()

if __name__ == "__main__":
    main()
