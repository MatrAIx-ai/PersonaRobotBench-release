"""Initial prop fit for explicit wrist inference; body23 and clock unchanged."""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess,sys
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Sdf
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import load_adapter,reference_similarity
from fit_racket_scene_objects import matrix_pose
from audit_initial_prop_overlaps import solid_points
from convex_signed_distance_coal import convex
from sphere_convex_contact import query
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[606,607],required=True);p.add_argument('--wrists',type=Path,required=True);p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number);refs,record=load_adapter(a.wrists,source,digest,a.number)
similarity=reference_similarity(source,refs);assert similarity['unchanged_nonwrist_joints']==23 and similarity['nonwrist_max_error_rad']==0
src=a.preparation/'scene'/str(a.number)
deps={str(f):sha(f) for f in (motion,a.wrists,a.preparation/'finger_adapter.json',src/'initial.usdc',src/'private_scoring_config.json',Path(__file__),(root/'scripts/prepare_repair50_source_initial_pose_v83_cs01.py').resolve())}
a.output.mkdir(parents=True,exist_ok=False);shutil.copyfile(a.wrists,a.output/'wrist_adapter.json');shutil.copyfile(a.preparation/'finger_adapter.json',a.output/'finger_adapter.json')
subprocess.run([sys.executable,str(root/'scripts/prepare_repair50_source_initial_pose_v83_cs01.py'),'--number',str(a.number),'--wrists',str(a.wrists),'--fingers',str(a.output/'finger_adapter.json'),'--output',str(a.output/'preview')],check=True)
stage=Usd.Stage.Open(str(src/'initial.usdc'));new=Usd.Stage.Open(str(a.output/'preview/initial.usdc'))
def world(s,path):return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(s.GetPrimAtPath(path))).T
palm='/World/Robot/right_hand/right_hand_palm_link';ballpath='/World/Objects/basketball'
local=np.linalg.inv(world(stage,palm))@world(stage,ballpath);target=world(new,palm)@local
stage.RemovePrim('/World/Robot');assert Sdf.CopySpec(new.GetRootLayer(),Sdf.Path('/World/Robot'),stage.GetRootLayer(),Sdf.Path('/World/Robot'))
matrix_pose(stage.GetPrimAtPath(ballpath),target)
cache=UsdGeom.XformCache();ball=stage.GetPrimAtPath(ballpath);sphere=next(p for p in Usd.PrimRange(ball) if p.IsA(UsdGeom.Sphere));radius=UsdGeom.Sphere(sphere).GetRadiusAttr().Get();center=world(stage,str(sphere.GetPath()))[:3,3];gaps=[]
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
    owner=prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    m=world(stage,str(owner.GetPath()));vertices=(solid_points(prim,cache)-m[:3,3])@m[:3,:3]
    gap,n,point=query(convex(vertices),m,radius,center);gaps.append(dict(owner=str(owner.GetPath()),path=str(prim.GetPath()),gap_m=gap))
minimum=min(x['gap_m'] for x in gaps);clear=minimum>=-1e-7
folder=a.output/'scene'/str(a.number);shutil.copytree(src,folder);stage.GetRootLayer().Export(str(folder/'initial.usdc'))
fit=json.loads((folder/'fit.json').read_text());fit['inferred_wrist_scene_rebind']=dict(all29_reference_rmse_rad=similarity['all29_joint_rmse_rad'],initial_prop_pose_only=True,wrists_passthrough_sha256=sha(a.wrists),initial_clearance_pass=clear);(folder/'fit.json').write_text(json.dumps(fit,indent=2))
assert all(sha(Path(f))==h for f,h in deps.items())
report=dict(number=a.number,status='INFERRED_WRIST_INITIAL_GEOMETRY_CANDIDATE_REQUIRES_FULL_AUDIT' if clear else 'REJECTED_INFERRED_WRIST_INITIAL_OBJECT_OVERLAP',dependencies=deps,source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,all29_references_unchanged=similarity['all29_joint_rmse_rad']==0,source_body23_references_unchanged=True,finger_references_unchanged=True,source_reference_similarity=similarity,minimum_ball_robot_gap_m=minimum,initial_object_clearance_pass=clear,initial_ball_robot_gaps=gaps,physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes());print(json.dumps({k:v for k,v in report.items() if k not in ('dependencies','initial_ball_robot_gaps')}),flush=True)
