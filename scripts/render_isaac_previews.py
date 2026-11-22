"""Capture authentic Isaac Sim RGB previews from the delivered USD scenes.

Run with Isaac Sim Python, or: bash scripts/isaac_python.sh scripts/render_isaac_previews.py
Scene files are unchanged. Three physics steps initialize the renderer, then capture pauses physics.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
TASKS={'desk':'shared_desk','glass':'glass_organization','lift':'lift_table','travel':'travel_packing',
       'coffee':'coffee_station','kitchen':'kitchen_organization','shoes':'shoe_storage','laundry':'laundry_organization',
       'dining':'dining_table','bedside':'bedside_table','handover':'mug_handover','living':'living_room','beverage':'beverage_selection',
       'wine':'wine_bottle','toys':'toy_cleanup','plant':'plant_placement','phone':'phone_placement','lamp':'lamp_dimmer',
       'drawer':'drawer_selection','tablet':'tablet_stand','speaker':'speaker_facing',
       'magazine':'magazine_placement','laptop':'laptop_lid','plants':'plant_arrangement','bathroom':'bathroom_counter',
       'mail':'mail_sorting','bottles':'bottle_storage','charging':'charging_station','entryway':'entryway_tidy',
       'dishes':'dish_putaway','cleaning':'cleaning_supplies','reading':'reading_corner',
       'containers':'container_stacking','organizer':'drawer_organizer','tray':'serving_tray_loading',
       'pegboard':'tool_pegboard_setup',
       'jars':'jar_sorting','waste':'waste_sorting','wash':'laundry_sorting','safety':'child_pet_safety',
       'monitor':'monitor_height','lunch':'lunch_packing','plates':'dish_separation','cutting':'cutting_station',
       'pantry':'pantry_loading','tea':'tea_service','scent':'scent_shelf','figurines':'figurine_display'}
NEW_TASK_KEYS=tuple(TASKS)[12:]
# Tasks 88-94 ('--task 88-94' renders only these).
TASKS.update({'clearing':'table_clearing','approachside':'approach_side','closing':'cabinet_closing',
              'hallway':'hallway_pickup','stove':'stove_setup','mugs':'mug_storage'})
TASK_88_94_KEYS=('clearing','approachside','closing','hallway','stove','mugs')
# Imported task packages have their own evidence; do not extend historical cohorts.
TASKS.update({'supply':'supply_rack', 'medication':'medication_prep'})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['all','new','88-94',*TASKS],default='all')
    parser.add_argument('--layout',choices=['all','initial','A','B','C'],default='all')
    parser.add_argument('--width',type=int,default=1600)
    parser.add_argument('--height',type=int,default=1000)
    parser.add_argument('--subframes',type=int,default=4)
    args=parser.parse_args()
    if min(args.width,args.height,args.subframes)<1:parser.error('Capture settings must be positive.')
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'renderer':'RealTimePathTracing','width':args.width,'height':args.height,
                       'denoiser':True})
    try:
        import numpy as np
        import carb.settings
        from PIL import Image
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        from pxr import Gf,UsdGeom,Usd,UsdPhysics
        from isaacsim.core.simulation_manager import SimulationManager
        try:
            from isaacsim.core.rendering_manager import RenderingManager
        except ImportError:
            RenderingManager=None
        try:
            from importlib.metadata import version
            isaac_version=version('isaacsim')
        except Exception:
            isaac_version='6.0'
        def render_frame():
            if RenderingManager is None:
                app.update()
            else:
                RenderingManager.render()
        context=omni.usd.get_context()
        timeline=omni.timeline.get_timeline_interface()
        carb.settings.get_settings().set_bool("/rtx/hydra/supportMultiTickRate",True)
        rep.orchestrator.set_capture_on_play(False)
        groups={'new':NEW_TASK_KEYS,'88-94':TASK_88_94_KEYS}
        tasks=TASKS if args.task=='all' else ({k:TASKS[k] for k in groups[args.task]} if args.task in groups else {args.task:TASKS[args.task]})
        for task,folder in tasks.items():
            personas=tuple(json.loads((ROOT / "tasks" / folder/'config/personas.json').read_text()))
            layouts=['initial',*personas] if args.layout=='all' else [args.layout]
            if any(layout!='initial' and layout not in personas for layout in layouts):
                raise ValueError(f'{folder} does not define layout {args.layout}.')
            out=ROOT / "tasks" / folder/'previews';out.mkdir(exist_ok=True)
            records={}
            manifest=out/'isaac_capture_manifest.json'
            if manifest.exists():records=json.loads(manifest.read_text()).get('captures',{})
            for layout in layouts:
                scene=ROOT / "tasks" / folder/'scenes'/((folder+'_g1.usda') if layout=='initial' else ('goal_'+layout+'.usda'))
                scene_hash=hashlib.sha256(scene.read_bytes()).hexdigest()
                timeline.pause()
                if not context.open_stage(str(scene)):raise RuntimeError('Failed to open '+str(scene))
                print("STAGE_OPENED",task,layout,flush=True)
                context.get_stage().SetEditTarget(context.get_stage().GetSessionLayer())
                for _ in range(5):render_frame()
                if hasattr(SimulationManager,'setup_simulation'):
                    SimulationManager.setup_simulation(dt=1/120,device="cpu")
                else:
                    SimulationManager.set_physics_sim_device('cpu')
                    SimulationManager.set_physics_dt(1/120)
                    SimulationManager.initialize_physics()
                timeline.play()
                for _ in range(3):
                    SimulationManager.step()
                    render_frame()
                timeline.pause()
                timeline.set_auto_update(False)
                timeline.commit_silently()
                print("PHYSICS_READY",flush=True)
                stage=context.get_stage()
                if hasattr(stage,'GetCompositionErrors') and stage.GetCompositionErrors():
                    raise RuntimeError('Scene has composition errors.')
                robot=stage.GetPrimAtPath('/World/Robot')
                if sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))!=43:raise RuntimeError('G1 failed to load.')
                stage.SetEditTarget(stage.GetSessionLayer())
                camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Cameras/Overview'))
                cfg=json.loads((ROOT / "tasks" / folder/"config/task.json").read_text())["preview_camera"]
                focal_length=cfg.get('focal_length_mm',26.0)
                camera.CreateFocalLengthAttr().Set(focal_length)
                target=list(cfg["target"])
                if 'focal_length_mm' not in cfg:target[2]-=.12
                transform=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cfg["position"]),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse()
                camera.GetPrim().GetAttribute("xformOp:transform").Set(transform)
                camera.CreateHorizontalApertureAttr().Set(24.0)
                camera.CreateVerticalApertureAttr().Set(24.0*args.height/args.width)
                rp=rep.create.render_product('/World/Cameras/Overview',(args.width,args.height))
                annotator=rep.AnnotatorRegistry.get_annotator('rgb')
                annotator.attach(rp)
                for _ in range(5):render_frame()
                print("PRODUCT_READY",flush=True)
                app.reset_render_settings()
                before=timeline.get_current_time()
                # Zero time advancement prevents the reference layouts moving during capture.
                rep.orchestrator.step(rt_subframes=args.subframes,delta_time=0.0,pause_timeline=True)
                print("FRAME_RENDERED",flush=True)
                rep.orchestrator.step(rt_subframes=args.subframes,delta_time=0.0,pause_timeline=True)
                print("FRAME_RENDERED",flush=True)
                rep.orchestrator.wait_until_complete()
                for _ in range(8):render_frame()
                print("RENDER_MODE",carb.settings.get_settings().get("/rtx/rendermode"),"MULTITICK",carb.settings.get_settings().get("/rtx/hydra/supportMultiTickRate"),flush=True)
                rgb=np.asarray(annotator.get_data())
                print('RGB_DATA',rgb.shape,str(rgb.dtype),float(rgb.min()),float(rgb.max()),float(rgb.std()),flush=True)
                if rgb.ndim!=3 or rgb.shape[:2]!=(args.height,args.width) or rgb.shape[2]<3:
                    raise RuntimeError('RGB capture did not return the requested image.')
                pixels=rgb[:,:,:3].astype(np.uint8)
                if float(pixels.std())<5:raise RuntimeError('RGB capture is blank or nearly constant.')
                file=out/('isaac_initial.png' if layout=='initial' else 'isaac_goal_'+layout+'.png')
                Image.fromarray(pixels).save(file)
                after=timeline.get_current_time()
                annotator.detach();rp.destroy()
                rep.orchestrator.wait_until_complete()
                print("CAPTURE_TIME",before,after,flush=True)
                if hashlib.sha256(scene.read_bytes()).hexdigest()!=scene_hash:raise RuntimeError('Capture modified the source scene.')
                records[layout]={'scene':str(scene.relative_to(ROOT)),'scene_sha256':scene_hash,
                    'image':str(file.relative_to(ROOT)),'image_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                    'resolution':[args.width,args.height],'renderer':f'Isaac Sim {isaac_version} RealTimePathTracing',
                    'rt_subframes':args.subframes,
                    'camera':'/World/Cameras/Overview','capture_focal_length':focal_length,'capture_look_target':target,'capture_horizontal_aperture':24.0,
                    'physics_warmup_steps':3,'timeline_delta_seconds':after-before,'layout_scope':'common initial scene' if layout=='initial' else 'directly authored persona reference; not robot execution'}
                manifest.write_text(json.dumps({'capture_source':'Isaac Sim RGB annotator; actual USD geometry','captures':records},indent=2)+'\n')
                print('CAPTURED',task,layout,file.relative_to(ROOT),flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()

if __name__=='__main__':main()
