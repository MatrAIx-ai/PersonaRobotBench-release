"""Static, paused initial-scene inspection from the racket side; no simulation."""
import argparse,os
from pathlib import Path
import numpy as np
from isaacsim import SimulationApp
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
gpu=int(os.environ.get('ISAAC_GPU_INDEX','3'));app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False))
import omni.usd,omni.timeline
import omni.replicator.core as rep
from pxr import UsdGeom,Gf
from PIL import Image
ctx=omni.usd.get_context();omni.timeline.get_timeline_interface().pause()
try:
 for file in sorted(a.input.glob('*/initial.usdc')):
  ctx.open_stage(str(file))
  for _ in range(4):app.update()
  stage=ctx.get_stage();cache=UsdGeom.XformCache();matrix=lambda path:np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
  palm=matrix('/World/Robot/right_hand/right_hand_palm_link')[:3,3];pelvis=matrix('/World/Robot/pelvis')[:3,3];grip=(matrix('/World/Objects/tennis_racket')@np.array([0,-.18,0,1]))[:3];outward=palm-pelvis;outward[2]=0;outward/=np.linalg.norm(outward);side=np.array([-outward[1],outward[0],0]);camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));rp=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([rp]);dst=a.output/file.parent.name;dst.mkdir(exist_ok=True)
  for name,center,distance,focal in [('overview',pelvis,2.8,27),('hand',(palm+grip)/2,.7,28)]:
   eye=center+distance*outward+.5*distance*side+np.array([0,0,.25*distance]);camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,center)),Gf.Vec3d(0,0,1)).GetInverse());camera.GetFocalLengthAttr().Set(focal)
   for _ in range(6):rep.orchestrator.step(delta_time=0,pause_timeline=True)
   Image.fromarray(rgb.get_data()[:,:,:3]).save(dst/(name+'.png'))
  rgb.detach();rp.destroy();ctx.close_stage();print('INITIAL_RENDER',file.parent.name,flush=True)
finally:app.close()
