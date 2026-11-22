"""Isaac Sim 6.0 inspector, physical policy runner, and example-layout viewer."""
import argparse
import importlib
import json
from pathlib import Path
from task_logic import ROOT,CONFIG,read_config

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona",choices=["A","B"],default="A")
    parser.add_argument("--mode",choices=["inspect","reference","simulate"],default="inspect")
    parser.add_argument("--policy",help="Importable module:factory returning step(observation,dt)")
    parser.add_argument("--table-height",type=float,help="Manual motor target in meters (0.68–1.12); requires --mode simulate")
    parser.add_argument("--steps",type=int,help="Update/physics-step limit; inspect/reference stay open if omitted")
    parser.add_argument("--headless",action="store_true")
    parser.add_argument("--free-base",action="store_true")
    parser.add_argument("--initial-layout",choices=["initial","A","B"],default="initial",help="Debug physics fixture: start from a reference layout; no manipulation demonstration")
    parser.add_argument("--home",action="store_true",help="Load the furnished home view with the same robot and task physics")
    parser.add_argument("--report")
    parser.add_argument("--capture",help="Directory for an RGB screenshot of the overview camera")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.headless and args.steps is None:
        parser.error("--headless requires --steps")
    if args.policy and args.mode != "simulate":
        parser.error("--policy requires --mode simulate")
    if args.table_height is not None:
        if args.mode != "simulate":
            parser.error("--table-height requires --mode simulate")
        lower, upper = CONFIG["mechanical_height_limits_m"]
        if not lower <= args.table_height <= upper:
            parser.error(f"--table-height must be between {lower} and {upper} meters")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless":args.headless,"width":1280,"height":800})
    try:
        import omni.usd
        import omni.timeline
        from pxr import Usd,UsdPhysics
        context = omni.usd.get_context()
        scene = (ROOT.parent.parent/"home_backgrounds"/f"{ROOT.name}_home_{args.initial_layout}.usda"
                 if args.home else ROOT/"scenes"/((CONFIG["scene_name"]+"_g1.usda") if args.initial_layout=="initial" else ("goal_"+args.initial_layout+".usda")))
        if not context.open_stage(str(scene)):
            raise RuntimeError("Unable to open "+str(scene))
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if args.free_base:
            stage.GetPrimAtPath("/World/Robot/TaskBaseAnchor").SetActive(False)
            UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/World/Robot/pelvis"))
        if args.mode == "reference":
            from build_scene import apply_reference
            apply_reference(stage,args.persona)
            print("REFERENCE LAYOUT: direct placement; this is not robot execution.",flush=True)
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
        print("Loaded",CONFIG["title"],"with G1 and 43 joints",flush=True)
        print("Instruction:",CONFIG["instruction"],"Persona:",args.persona,flush=True)
        if args.mode == "simulate":
            from isaac_task import PersonalizedTask,as_numpy
            from isaacsim.core.simulation_manager import SimulationManager
            from isaacsim.core.rendering_manager import RenderingManager
            task = PersonalizedTask(args.persona)
            dt = CONFIG["physics_dt"]
            SimulationManager.setup_simulation(dt=dt,device="cpu")
            omni.timeline.get_timeline_interface().play()
            for _ in range(5):
                SimulationManager.step()
                app.update()
            task.reset(reset_objects=args.initial_layout=="initial")
            initial_observation = task.observations()
            print("Physics initialized; policy observations available",flush=True)
            if args.table_height is not None:
                cfg = CONFIG["objects"]["tabletop"]
                initial_surface = cfg["initial_position"][2] + cfg["size"][2]/2
                drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/World/LiftTable/HeightJoint"), "linear")
                drive.GetTargetPositionAttr().Set(args.table_height - initial_surface)
                print(f"Manual lift motor target: {args.table_height:.2f} m (direct motor control).",flush=True)
            policy = None
            policy_actions_executed = 0
            policy_steps_executed = 0
            if args.policy:
                module,factory = args.policy.split(":",1)
                policy = getattr(importlib.import_module(module),factory)(task)
            done = False
            steps = 0
            while app.is_running() and (args.steps is None or steps < args.steps):
                if policy and not done:
                    action = policy.step(task.observations(),dt) or {}
                    policy_steps_executed += 1
                    task.apply_joint_targets(action.get("joint_targets_rad",{}))
                    policy_actions_executed += bool(action.get("joint_targets_rad"))
                    done = bool(action.get("done",False))
                SimulationManager.step()
                RenderingManager.render()
                app.update()
                steps += 1
            result = task.score()
            result.update({"mode":"simulate","initial_layout":args.initial_layout,"policy":args.policy,"policy_done":done,"physics_steps":steps,
                           "initial_object_state":initial_observation["objects"],"initial_robot":initial_observation["robot"],"final_robot":task.observations()["robot"],
                           "runtime_check":"Physics and policy action execution; task success requires a manipulation policy."})
            if args.table_height is not None:
                result["manual_table_height_m"] = args.table_height
                result["runtime_check"] = "Manual table motor command under physics; success does not demonstrate robot button pressing."
            if hasattr(policy,"joint"):
                name = policy.joint
                index = result["final_robot"]["joint_names"].index(name)
                actual = result["final_robot"]["joint_positions_rad"][index]
                result["action_check"] = {"joint":name,"initial_rad":policy.initial,"target_rad":policy.target,"actual_rad":actual,
                                          "moved":abs(actual-policy.initial)>.025,"target_error_rad":abs(actual-policy.target)}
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
            if args.report:
                Path(args.report).parent.mkdir(parents=True,exist_ok=True)
                Path(args.report).write_text(json.dumps(result,indent=2)+"\n")
            print(json.dumps({key:value for key,value in result.items() if key not in ("initial_robot","final_robot","initial_object_state","final_object_state")},indent=2),flush=True)
            omni.timeline.get_timeline_interface().pause()
        else:
            count = 0
            while app.is_running() and (args.steps is None or count < args.steps):
                app.update()
                count += 1
        if args.capture:
            import omni.replicator.core as rep
            writer = rep.WriterRegistry.get("BasicWriter")
            writer.initialize(output_dir=str(Path(args.capture).resolve()),rgb=True)
            product = rep.create.render_product("/World/Cameras/Overview",(1280,800))
            writer.attach(product)
            rep.orchestrator.step(rt_subframes=4,pause_timeline=True)
            rep.orchestrator.wait_until_complete()
            writer.detach()
            product.destroy()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()

if __name__ == "__main__":
    main()
