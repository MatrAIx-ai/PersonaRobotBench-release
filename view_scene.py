"""Open a delivered USD in Isaac Sim and keep it visible until the window closes."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scripts.task_registry import ALIASES, NUMBERS, resolve_task
from scripts.background_paths import scene_path
parser.add_argument("--task", choices=(*ALIASES, *NUMBERS), default="desk")
parser.add_argument("--scene", choices=("initial", "A", "B", "C", "D", "environment", "desk"), default="initial")
parser.add_argument("--home", action="store_true", help="Open the furnished background for this task")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--steps", type=int, help="Optional update limit for a loading check")
args = parser.parse_args()
if args.home and args.scene in ("environment", "desk"):
    parser.error("--home supports persona scenes and the initial scene")
if args.headless and not args.steps:
    parser.error("--headless requires --steps")
if args.steps is not None and args.steps < 1:
    parser.error("--steps must be positive")

folder = resolve_task(args.task)
if args.scene in ("A", "B", "C", "D"):
    import json
    personas = json.loads((ROOT / "tasks" / folder / "config/personas.json").read_text())
    if args.scene not in personas:
        parser.error(f"Task {args.task} has no User {args.scene} scene")
try:
    scene = scene_path(ROOT / "tasks" / folder, args.scene, home=args.home)
except (ValueError, FileNotFoundError) as error:
    parser.error(str(error))

from isaacsim import SimulationApp

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 800})
try:
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    context = omni.usd.get_context()
    if not context.open_stage(str(scene)):
        raise RuntimeError(f"Unable to open {scene}")
    for _ in range(30):
        app.update()
    stage = context.get_stage()
    if stage is None or not stage.GetPrimAtPath("/World"):
        raise RuntimeError("The scene did not load")
    stage.SetEditTarget(stage.GetSessionLayer())
    if args.scene not in ("desk", "environment"):
        robot = stage.GetPrimAtPath("/World/Robot")
        joints = [p for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.RevoluteJoint)]
        if not joints:
            raise RuntimeError("The G1 robot's articulation failed to load")
        print(f"G1 robot loaded: {len(joints)} revolute joints", flush=True)
    if not args.headless:
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        if viewport:
            viewport.camera_path = "/World/Cameras/Overview"
    print(f"Opened {scene}", flush=True)
    print("Camera: /World/Cameras/Overview. Close the window to exit.", flush=True)
    updates = 0
    while app.is_running() and (args.steps is None or updates < args.steps):
        app.update()
        updates += 1
finally:
    app.close()
