"""Capture all twelve visual-only home backdrops from Isaac Sim RTX."""
from pathlib import Path
import hashlib
import json
import argparse
from home_cameras import CAMERA_POSES, DEFAULT_POSE

HERE=Path(__file__).resolve().parent
TASKS=("shared_desk","glass_organization","lift_table","travel_packing",
       "coffee_station","kitchen_organization","shoe_storage","laundry_organization",
       "dining_table","bedside_table","mug_handover","living_room")
ROOT=HERE.parent
IMAGES=HERE/"previews"
IMAGES.mkdir(exist_ok=True)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tasks",nargs="*",choices=TASKS,default=list(TASKS))
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"renderer":"RealTimePathTracing","width":1600,"height":1000,"denoiser":True})
try:
    import numpy as np
    import carb.settings
    import omni.usd, omni.timeline, omni.replicator.core as rep
    from PIL import Image,ImageDraw,ImageFont
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager
    context=omni.usd.get_context()
    timeline=omni.timeline.get_timeline_interface()
    carb.settings.get_settings().set_bool("/rtx/hydra/supportMultiTickRate",True)
    rep.orchestrator.set_capture_on_play(False)
    manifest_path=IMAGES/"all_twelve_render_manifest.json"
    records=json.loads(manifest_path.read_text()).get("captures",{}) if manifest_path.exists() else {}
    for number,task in enumerate(TASKS,1):
        if task not in args.tasks:continue
        source=HERE/f"{task}_home_initial.usda"
        original=ROOT / "tasks"/task/"scenes"/f"{task}_g1.usda"
        original_hash=hashlib.sha256(original.read_bytes()).hexdigest()
        timeline.pause()
        if not context.open_stage(str(source)):
            raise RuntimeError(f"Failed to open {source}")
        print("STAGE_OPENED",number,task,flush=True)
        stage=context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if stage.GetCompositionErrors():
            raise RuntimeError(f"{task}: {stage.GetCompositionErrors()}")
        for _ in range(5):RenderingManager.render()
        SimulationManager.setup_simulation(dt=1/120,device="cpu")
        timeline.play()
        for _ in range(3):
            SimulationManager.step();RenderingManager.render()
        timeline.pause();timeline.set_auto_update(False);timeline.commit_silently()
        robot=stage.GetPrimAtPath("/World/Robot")
        if sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))!=43:
            raise RuntimeError(f"{task}: G1 failed to load")
        camera=UsdGeom.Camera(stage.GetPrimAtPath("/World/Cameras/Overview"))
        camera.CreateFocalLengthAttr().Set(22.0)
        camera.CreateHorizontalApertureAttr().Set(24.0)
        camera.CreateVerticalApertureAttr().Set(15.0)
        position,target=CAMERA_POSES.get(task,DEFAULT_POSE)
        camera.GetPrim().GetAttribute("xformOp:transform").Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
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
            raise RuntimeError(f"{task}: blank or invalid image {rgb.shape}")
        output=IMAGES/f"{number:02d}_{task}_home.png"
        Image.fromarray(rgb[:,:,:3].astype(np.uint8)).save(output)
        annotator.detach();product.destroy()
        rep.orchestrator.wait_until_complete()
        if hashlib.sha256(original.read_bytes()).hexdigest()!=original_hash:
            raise RuntimeError(f"{task}: original scene changed")
        records[task]={"task_number":number,"scene":source.name,
                       "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                       "original_scene_sha256":original_hash,
                       "image":output.name,"image_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
                       "resolution":[1600,1000],"renderer":"Isaac Sim 6.0 RealTimePathTracing",
                       "warmup_steps":3,"camera_position":position,"camera_target":target}
        print("CAPTURED",number,task,output,"std",float(rgb.std()),flush=True)
    # Present twelve actual Isaac Sim captures together for quick review.
    thumb_size=(720,450)
    gap=18
    label_h=46
    contact=Image.new("RGB",(4*720+5*gap,3*(450+label_h)+4*gap),(246,245,241))
    draw=ImageDraw.Draw(contact)
    try:font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",23)
    except OSError:font=ImageFont.load_default()
    titles=("1 · Shared desk","2 · Glass organization","3 · Lift table",
            "4 · Travel packing","5 · Coffee station","6 · Kitchen organization",
            "7 · Shoe storage","8 · Laundry organization","9 · Dining table",
            "10 · Bedside table","11 · Mug handover","12 · Living room")
    for idx,(task,title) in enumerate(zip(TASKS,titles)):
        tile=Image.open(IMAGES/f"{idx+1:02d}_{task}_home.png").convert("RGB").resize(thumb_size,Image.Resampling.LANCZOS)
        x=gap+(idx%4)*(720+gap)
        y=gap+(idx//4)*(450+label_h+gap)
        contact.paste(tile,(x,y))
        draw.text((x+10,y+458),title,font=font,fill=(35,39,36))
    sheet=IMAGES/"all_twelve_home_contact_sheet.png"
    contact.save(sheet,optimize=True)
    (IMAGES/"all_twelve_render_manifest.json").write_text(json.dumps({
        "scope":"Visual-only prototype; original physics scenes unchanged",
        "wall_material":"solid warm off-white RGB (0.91, 0.90, 0.86)",
        "contact_sheet":sheet.name,"captures":records},indent=2)+"\n")
    print("CONTACT_SHEET",sheet,flush=True)
finally:
    app.close()
