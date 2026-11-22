"""Capture furnished User A/B goal layouts in Isaac Sim RTX.

Initial-scene images come from render_all_twelve.py. This script adds the
two directly authored goal layouts for every task, without saving physics
warmup or camera edits back into the delivered USD files.
"""
from pathlib import Path
import argparse
import hashlib
import json
from home_cameras import CAMERA_POSES, DEFAULT_POSE

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
IMAGES=HERE/"previews"
TASKS=("shared_desk","glass_organization","lift_table","travel_packing",
       "coffee_station","kitchen_organization","shoe_storage","laundry_organization",
       "dining_table","bedside_table","mug_handover","living_room")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tasks",nargs="*",choices=TASKS,default=list(TASKS))
parser.add_argument("--layouts",nargs="*",choices=("A","B"),default=["A","B"])
args=parser.parse_args()
initial_manifest=json.loads((IMAGES/"all_twelve_render_manifest.json").read_text())["captures"]
manifest_path=IMAGES/"home_persona_capture_manifest.json"
previous=json.loads(manifest_path.read_text()).get("captures",{}) if manifest_path.exists() else {}
captures={}
for task in TASKS:
    record=initial_manifest[task]
    source=HERE/record["scene"]
    image=IMAGES/record["image"]
    if hashlib.sha256(source.read_bytes()).hexdigest()!=record["source_sha256"]:
        raise RuntimeError(f"Initial USD hash mismatch: {task}")
    if hashlib.sha256(image.read_bytes()).hexdigest()!=record["image_sha256"]:
        raise RuntimeError(f"Initial render hash mismatch: {task}")
    captures[task]={"initial":dict(record,layout="initial")}
    for layout in ("A","B"):
        if task in previous and layout in previous[task]:
            captures[task][layout]=previous[task][layout]

from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"renderer":"RealTimePathTracing",
                   "width":1600,"height":1000,"denoiser":True})
try:
    import numpy as np
    import carb.settings
    import omni.usd,omni.timeline,omni.replicator.core as rep
    from PIL import Image
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager
    context=omni.usd.get_context()
    timeline=omni.timeline.get_timeline_interface()
    carb.settings.get_settings().set_bool("/rtx/hydra/supportMultiTickRate",True)
    rep.orchestrator.set_capture_on_play(False)
    for number,task in enumerate(TASKS,1):
        if task not in args.tasks:continue
        for layout in args.layouts:
            source=HERE/f"{task}_home_{layout}.usda"
            original=ROOT / "tasks"/task/"scenes"/f"goal_{layout}.usda"
            original_hash=hashlib.sha256(original.read_bytes()).hexdigest()
            timeline.pause()
            if not context.open_stage(str(source)):
                raise RuntimeError(f"Failed to open {source}")
            print("STAGE_OPENED",number,task,layout,flush=True)
            stage=context.get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
            if stage.GetCompositionErrors():
                raise RuntimeError((task,layout,stage.GetCompositionErrors()))
            for _ in range(5):RenderingManager.render()
            SimulationManager.setup_simulation(dt=1/120,device="cpu")
            timeline.play()
            for _ in range(3):
                SimulationManager.step();RenderingManager.render()
            timeline.pause();timeline.set_auto_update(False);timeline.commit_silently()
            robot=stage.GetPrimAtPath("/World/Robot")
            if sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))!=43:
                raise RuntimeError(f"{task} {layout}: G1 failed to load")
            camera=UsdGeom.Camera(stage.GetPrimAtPath("/World/Cameras/Overview"))
            camera.CreateFocalLengthAttr().Set(22.0)
            camera.CreateHorizontalApertureAttr().Set(24.0)
            camera.CreateVerticalApertureAttr().Set(15.0)
            position,target=CAMERA_POSES.get(task,DEFAULT_POSE)
            camera.GetPrim().GetAttribute("xformOp:transform").Set(
                Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position),
                                         Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
            product=rep.create.render_product("/World/Cameras/Overview",(1600,1000))
            annotator=rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            for _ in range(5):RenderingManager.render()
            app.reset_render_settings()
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=6,delta_time=0,pause_timeline=True)
            rep.orchestrator.wait_until_complete()
            for _ in range(10):RenderingManager.render()
            rgb=np.asarray(annotator.get_data())
            if rgb.ndim!=3 or rgb.shape[:2]!=(1000,1600) or rgb.shape[2]<3 or float(rgb.std())<5:
                raise RuntimeError(f"{task} {layout}: blank or invalid capture {rgb.shape}")
            image=IMAGES/f"{number:02d}_{task}_home_{layout}.png"
            Image.fromarray(rgb[:,:,:3].astype(np.uint8)).save(image)
            annotator.detach();product.destroy()
            rep.orchestrator.wait_until_complete()
            if hashlib.sha256(original.read_bytes()).hexdigest()!=original_hash:
                raise RuntimeError(f"{task} {layout}: original task USD changed")
            captures[task][layout]={
                "task_number":number,"layout":layout,
                "scene":source.name,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                "original_scene_sha256":original_hash,
                "image":image.name,"image_sha256":hashlib.sha256(image.read_bytes()).hexdigest(),
                "resolution":[1600,1000],"renderer":"Isaac Sim 6.0 RealTimePathTracing",
                "warmup_steps":3,"camera_position":position,"camera_target":target,
                "layout_scope":"directly authored persona reference; not robot execution",
            }
            manifest_path.write_text(json.dumps({
                "capture_source":"Isaac Sim RGB annotator; furnished USD geometry",
                "scope":"Background is visual-only; goal layouts are direct placements",
                "captures":captures},indent=2)+"\n")
            print("CAPTURED",number,task,layout,image,"std",float(rgb.std()),flush=True)
finally:
    app.close()
