"""Independent static vessel water-volume calibration, never a task PASS.

No robot or motion is loaded into physics. The source scene is read-only.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--rest',type=float,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','2'))
app=SimulationApp({'headless':True,'active_gpu':gpu,'physics_gpu':gpu,'multi_gpu':False,'limit_cpu_threads':6,'create_new_stage':False})
try:
 import omni.usd,omni.physx,omni.timeline,carb
 from pxr import Usd,UsdGeom,UsdPhysics,Gf
 from isaacsim.core.api import World
 from isaacsim.core.simulation_manager import SimulationManager
 from omni.physx.bindings import _physx
 from scipy.spatial import ConvexHull
 context=omni.usd.get_context();context.open_stage(a.scene);stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
 stage.GetPrimAtPath('/World/Actors').SetActive(False)
 root='/World/SourceSceneCandidate/Objects/pitcher';pitcher=stage.GetPrimAtPath(root)
 # Container isolated from hands, cup and table. The fixed container is a
 # laboratory fixture, never evidence for a successful grasp.
 for prim in list(stage.Traverse()):
  if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
 xf=UsdGeom.Xformable(pitcher);xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(0,0,3));xf.AddOrientOp().Set(Gf.Quatf(1));UsdPhysics.RigidBodyAPI(pitcher).CreateRigidBodyEnabledAttr(True);UsdPhysics.RigidBodyAPI(pitcher).CreateKinematicEnabledAttr(True)
 system=stage.GetPrimAtPath('/World/MaterialSystem')
 for name,value in {'fluidRestOffset':a.rest,'restOffset':a.rest/.6,'solidRestOffset':a.rest/.6,'particleContactOffset':a.rest*1.7,'contactOffset':a.rest*1.7}.items():system.GetAttribute(name).Set(value)
 pts=UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles'));count=len(pts.GetPointsAttr().Get());spacing=.003684;grid=np.arange(-.025,.025,spacing)
 initial=np.array([[x,y,z+3] for z in np.arange(.007,.153,spacing) for x in grid for y in grid if x*x+y*y<.025**2])[:count];assert len(initial)==count
 pts.GetPointsAttr().Set([Gf.Vec3f(*v) for v in initial]);pts.GetVelocitiesAttr().Set([Gf.Vec3f(0)]*count);pts.GetWidthsAttr().Set([a.rest*2]*count)
 carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_PARTICLES_TO_USD,True);carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_TO_USD,True);carb.settings.get_settings().set_bool('/app/player/playSimulations',False)
 world=World(physics_dt=1/240,physics_prim_path='/World/Physics',stage_units_in_meters=1,device='cpu');world.get_physics_context().enable_gpu_dynamics(True);world.get_physics_context().set_broadphase_type('GPU')
 SimulationManager.enable_warm_start_callback(False);SimulationManager.enable_post_warm_start_callback(False)
 timeline=omni.timeline.get_timeline_interface();timeline.set_auto_update(False);timeline.play();app.update();timeline.pause();app.update()
 interface=omni.physx.get_physx_interface();interface.force_load_physics_from_usd();interface.start_simulation();sim=omni.physx.get_physx_simulation_interface()
 snapshots=[]
 for step in range(1440):
  sim.simulate(1/240,step/240);sim.fetch_results()
  if (step+1)%240==0:
   values=np.asarray(pts.GetPointsAttr().Get());inside=values[(np.linalg.norm(values[:,:2],axis=1)<.032)&(values[:,2]>3)&(values[:,2]<3.17)];top=float(np.quantile(inside[:,2],.99)-3);bottom=.003
   snapshots.append({'seconds':(step+1)/240,'retained_particles':len(inside),'center_hull_ml':float(ConvexHull(inside).volume*1e6),'free_surface_99_m':top,'geometric_volume_to_surface_ml':float(24*.029**2*np.tan(np.pi/24)*(top+a.rest-bottom)*1e6)})
 a.output.mkdir(parents=True,exist_ok=True);np.save(a.output/'particles.npy',values)
 report={'scope':'INDEPENDENT_FIXED_CONTAINER_CALIBRATION_NOT_TASK_SUCCESS','fluid_rest_offset_m':a.rest,'initial_count':count,'declared_volume_ml':count*.05,'mass_kg':float(UsdPhysics.MassAPI(pts.GetPrim()).GetMassAttr().Get()),'snapshots':snapshots};(a.output/'calibration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
except Exception:
 import traceback
 a.output.mkdir(parents=True,exist_ok=True);(a.output/'error.txt').write_text(traceback.format_exc());raise
finally:app.close()
