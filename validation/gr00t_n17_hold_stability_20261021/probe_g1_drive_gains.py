import os,json
from pathlib import Path
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");os.environ.update(OMNI_KIT_ACCEPT_EULA="YES",XDG_CACHE_HOME=str(r/"isaac-cache"),TMPDIR=str(r),OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1")
from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"hide_ui":True,"active_gpu":1,"physics_gpu":1,"multi_gpu":False,"max_gpu_count":1,"create_new_stage":True,"disable_viewport_updates":True,"limit_cpu_threads":4})
try:
 import omni.usd
 from pxr import UsdPhysics
 context=omni.usd.get_context();assert context.open_stage("/dev/shm/personarobotbench_gr00t_20261019/repo/tasks/glass_organization/scenes/glass_organization_g1.usda")
 for _ in range(8):app.update()
 rows=[]
 for prim in context.get_stage().Traverse():
  if prim.IsA(UsdPhysics.RevoluteJoint):
   drive=UsdPhysics.DriveAPI.Get(prim,"angular");rows.append({"joint":prim.GetName(),"has_drive":bool(drive),"stiffness":drive.GetStiffnessAttr().Get() if drive else None,"damping":drive.GetDampingAttr().Get() if drive else None,"max_force":drive.GetMaxForceAttr().Get() if drive else None})
 (r/"g1_authored_drive_parameters.json").write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
finally:app.close()
