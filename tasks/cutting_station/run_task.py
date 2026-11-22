"""Isaac Sim 6.0 inspector, physical policy runner, and example-layout viewer."""
import argparse
import importlib
import json
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.background_paths import scene_path
from task_logic import ROOT,CONFIG,read_config

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona",choices=["A","B"],default="A")
    parser.add_argument("--mode",choices=["inspect","reference","simulate"],default="inspect")
    parser.add_argument("--policy",help="Importable module:factory returning step(observation,dt)")
    parser.add_argument("--steps",type=int,help="Update/physics-step limit; inspect/reference stay open if omitted")
    parser.add_argument("--headless",action="store_true")
    parser.add_argument("--free-base",action="store_true")
    parser.add_argument("--initial-layout",choices=["initial","A","B"],default="initial",help="Debug physics fixture: start from a reference layout; no manipulation demonstration")
    parser.add_argument("--home",action="store_true",help="Load the furnished background for this task")
    parser.add_argument("--report")
    parser.add_argument("--capture",help="Directory for an RGB screenshot of the overview camera")
    parser.add_argument("--cameras",help="Comma-separated camera prim paths streamed into policy observations (e.g. /World/Cameras/Overview)")
    parser.add_argument("--camera-resolution",default="640x400")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.headless and args.steps is None:
        parser.error("--headless requires --steps")
    if args.policy and args.mode != "simulate":
        parser.error("--policy requires --mode simulate")
    try:
        scene = scene_path(ROOT, args.initial_layout, home=args.home, scene_name=CONFIG["scene_name"])
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    from isaacsim import SimulationApp
    app = SimulationApp({"headless":args.headless,"width":1280,"height":800})
    try:
        import omni.usd
        import omni.timeline
        from pxr import Usd,UsdPhysics
        context = omni.usd.get_context()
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
            if args.cameras:
                width,height = (int(v) for v in args.camera_resolution.lower().split("x"))
                task.enable_cameras([c.strip() for c in args.cameras.split(",") if c.strip()],(width,height))
                for _ in range(3):
                    RenderingManager.render()
                    app.update()
            initial_observation = task.observations()
            initial_observation.pop("cameras",None)
            print("Physics initialized; policy observations available",flush=True)
            policy = None
            if args.policy:
                module,factory = args.policy.split(":",1)
                policy = getattr(importlib.import_module(module),factory)(task)
            done = False
            steps = 0
            while app.is_running() and (args.steps is None or steps < args.steps):
                if policy and not done:
                    action = policy.step(task.observations(),dt) or {}
                    task.apply_joint_targets(action.get("joint_targets_rad",{}))
                    done = bool(action.get("done",False))
                SimulationManager.step()
                RenderingManager.render()
                app.update()
                steps += 1
            result = task.score()
            if args.cameras:
                final = task.observations().get("cameras",{})
                result["camera_streams"] = {name:(list(frame.shape) if frame is not None else None) for name,frame in final.items()}
                if args.report:
                    from PIL import Image
                    for name,frame in final.items():
                        if frame is not None:
                            Image.fromarray(frame).save(Path(args.report).with_name(Path(args.report).stem+f"_{name}.png"))
            result.update({"mode":"simulate","initial_layout":args.initial_layout,"policy":args.policy,"policy_done":done,"physics_steps":steps,
                           "initial_object_state":initial_observation["objects"],"initial_robot":initial_observation["robot"],"final_robot":task.observations()["robot"],
                           "runtime_check":"Physics and policy action execution; task success requires a manipulation policy.",
                           "progress":result.get("metrics",{}).get("progress")})
            if hasattr(policy,"joint"):
                name = policy.joint
                index = result["final_robot"]["joint_names"].index(name)
                actual = result["final_robot"]["joint_positions_rad"][index]
                result["action_check"] = {"joint":name,"initial_rad":policy.initial,"target_rad":policy.target,"actual_rad":actual,
                                          "moved":abs(actual-policy.initial)>.025,"target_error_rad":abs(actual-policy.target)}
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
