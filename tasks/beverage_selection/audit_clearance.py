"""Audit native collider clearance from an archived measured trajectory (Isaac)."""
import argparse,gzip,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT.parent.parent),str(ROOT.parent),str(ROOT)]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--stride',type=int,default=12);args=p.parse_args()
if args.stride<1:p.error('Positive stride required')
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'enable_crashreporter':False})
try:
 import omni.usd
 from beverage_selection._support.scene_setup import configure_stage
 from beverage_selection._support.clearance import ClearanceAudit
 from beverage_selection._support.kinematics import USDJointKinematics
 from pxr import UsdPhysics,PhysxSchema
 report=json.loads((args.directory/'report.json').read_text()) if (args.directory/'report.json').exists() else {'scene':'home'}
 path=ROOT.parent.parent/'home_backgrounds/beverage_selection_home_initial.usda' if report.get('scene')=='home' else ROOT/'scenes/beverage_selection_g1.usda'
 omni.usd.get_context().open_stage(str(path));stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer());configure_stage(stage)
 audit=ClearanceAudit(stage,USDJointKinematics(stage))
 filename='trace.json.gz' if (args.directory/'trace.json.gz').exists() else 'partial_trace.json.gz'
 rows=json.load(gzip.open(args.directory/filename,'rt'));selected='sparkling_water' if report.get('persona','A')=='A' else 'orange_juice'
 if report.get('control')=='wrong_drink':selected='orange_juice' if selected=='sparkling_water' else 'sparkling_water'
 for i in sorted(set(range(0,len(rows),args.stride))|{len(rows)-1}):
  audit.sample(rows[i],selected)
 result=audit.report();result['sample_stride']=args.stride;result['maximum_sample_interval_s']=args.stride/120
 result['articulation_roots']=[{'path':str(prim.GetPath()),'self_collisions':PhysxSchema.PhysxArticulationAPI(prim).GetEnabledSelfCollisionsAttr().Get()} for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
 from beverage_selection.verify_furnished import geometry_input
 result['geometry_input_sha256']=geometry_input(rows,selected,args.stride)
 result['trace_sha256']=hashlib.sha256((args.directory/filename).read_bytes()).hexdigest()
 result['all_samples_measured_link_poses']=all(r['pose_source']=='measured_link_poses' for r in result['samples'])
 result['minimum']={key:min(result['samples'],key=lambda r:r[key]['lower_m']) for key in ['self','environment','idle_environment']}
 result['minimum_required_m']={'self':.003,'environment':.003,'idle_environment':.010}
 result['checks']={key:result['minimum'][key][key]['lower_m']>=limit for key,limit in result['minimum_required_m'].items()}
 result['checks']['measured_link_pose_coverage']=result['all_samples_measured_link_poses']
 result['passed']=all(result['checks'].values())
 (args.directory/'clearance.json').write_text(json.dumps(result,indent=2)+'\n')
 print('CLEARANCE_SUMMARY',json.dumps({k:result[k] for k in ['robot_colliders','environment_colliders','minimum','articulation_roots']}),flush=True)
finally:app.close()
