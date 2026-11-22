"""Explicit user-authorized G1 miniature variant, separate from canonical ball.
Generalized to605/606 using an explicitly transferred inferred hand template;
its native category references must already be rebound to the current source.

Body23, wrist references and native inferred finger arrays are unchanged.
Mass uses the canonical bulk-density scaling; inertia assumes a solid sphere.
Neither material nor miniature dimensions are source-camera measurements.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from inferred_finger_adapter import load_adapter
from fit_sports_initial_contact import source_for
from audit_initial_prop_overlaps import solid_points
from fit_racket_scene_objects import matrix_pose
from convex_signed_distance_coal import convex
from sphere_convex_contact import query

p=argparse.ArgumentParser()
p.add_argument('--number',type=int,choices=[605,606,607],required=True)
p.add_argument('--baseline-fingers',type=Path,required=True)
p.add_argument('--wrists',type=Path,required=True)
p.add_argument('--miniature-grasp',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1]
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number)
refs,record=load_adapter(a.baseline_fingers,source,digest,a.number)
old,old_record=load_adapter(a.miniature_grasp/'finger_adapter.json',source,digest,a.number)
mini=json.loads((a.miniature_grasp/'report.json').read_text());assert mini['radius_m']==.06
assert all(abs(refs[0][n]-v)<1e-10 for n,v in old[0].items() if n.startswith('right_'))
deps={str(p):sha(p) for p in (motion,a.baseline_fingers,a.wrists,a.miniature_grasp/'finger_adapter.json',a.miniature_grasp/'report.json')}
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
keys=('schema','number','observed','source_motion_sha256','original_timestamp_sha256','finger_positions_rad',
      'times_seconds','dynamic_finger_hands','finger_drive_gain_units','finger_drive_stiffness',
      'finger_drive_damping','articulated_physical_hand','authored_finger_contact_material')
derived={k:record[k] for k in keys if k in record}
derived.update(finger_drive_preload_rad={},controller_profile_delta=dict(
    parent_preload_rad=record.get('finger_drive_preload_rad',{}),current_preload_rad={},
    inferred_numeric_arrays_changed=False,other_controller_settings_changed=False),
    provenance='Explicit G1 miniature-ball experiment; preserve all native inferred angles and original source baseline',
    source_arrays_or_timestamps_modified=False,source_orientation_tracking='NOT_ACCEPTED',physical_success='NOT_VALIDATED')
fingers=a.output/'finger_adapter.json';fingers.write_text(json.dumps(derived,indent=2))
actual,_=load_adapter(fingers,source,digest,a.number);assert actual==refs
subprocess.run([sys.executable,str(root/'scripts/prepare_repair50_source_initial_pose_v83_cs01.py'),
    '--number',str(a.number),'--wrists',str(a.wrists),'--fingers',str(fingers),'--output',str(a.output/'preview')],check=True)
stage=Usd.Stage.Open(str(a.output/'preview/initial.usdc'));cache=UsdGeom.XformCache()
ball=stage.GetPrimAtPath('/World/Objects/basketball')
sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere))
radius=.06;mass=.6*(radius/.105)**3;inertia=.4*mass*radius**2
ratio=radius/.105
for v in Usd.PrimRange(ball):
    if not v.IsA(UsdGeom.Boundable):continue
    assert v.IsA(UsdGeom.Sphere) or v.IsA(UsdGeom.Cylinder),'Unsupported ball geometry must be scaled explicitly'
    x=UsdGeom.Xformable(v);assert not x.GetResetXformStack()
    local=np.asarray(x.GetLocalTransformation()).T.copy();local[:3,3]*=ratio;matrix_pose(v,local)
    if v.IsA(UsdGeom.Sphere):
        g=UsdGeom.Sphere(v);g.GetRadiusAttr().Set(g.GetRadiusAttr().Get()*ratio)
    else:
        g=UsdGeom.Cylinder(v);g.GetRadiusAttr().Set(g.GetRadiusAttr().Get()*ratio);g.GetHeightAttr().Set(g.GetHeightAttr().Get()*ratio)
    UsdGeom.Boundable(v).GetExtentAttr().Clear()
cache=UsdGeom.XformCache()
api=UsdPhysics.MassAPI.Apply(ball);api.CreateMassAttr(mass)
api.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia,inertia,inertia));api.CreateCenterOfMassAttr(Gf.Vec3f(0,0,0))
api.CreatePrincipalAxesAttr(Gf.Quatf(1,Gf.Vec3f(0,0,0)))
palm=stage.GetPrimAtPath('/World/Robot/right_hand/right_hand_palm_link')
pm=np.asarray(cache.GetLocalToWorldTransform(palm)).T
center=(pm@np.r_[mini['ball_center_palm_m'],1.])[:3]
current=np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3]
m=np.asarray(cache.GetLocalToWorldTransform(ball)).T.copy();m[:3,3]+=center-current;matrix_pose(ball,m)
rigid=UsdPhysics.RigidBodyAPI(ball);rigid.CreateVelocityAttr(Gf.Vec3f(0,0,0));rigid.CreateAngularVelocityAttr(Gf.Vec3f(0,0,0))
assert not rigid.GetKinematicEnabledAttr().Get()
ball.SetCustomDataByKey('robobench:variant','g1_adapted_miniature_ball')
cache=UsdGeom.XformCache();gaps=[]
for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not v.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is False:continue
    owner=v
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    pose=np.asarray(cache.GetLocalToWorldTransform(owner)).T
    vertices=(solid_points(v,cache)-pose[:3,3])@pose[:3,:3]
    gap,n,point=query(convex(vertices),pose,radius,center)
    gaps.append(dict(path=str(v.GetPath()),owner=str(owner.GetPath()),gap_m=gap,normal_world=n.tolist(),surface_point_world_m=point.tolist()))
(a.output/'initial_ball_geometry.json').write_text(json.dumps(dict(number=a.number,source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,gaps=gaps,minimum_gap_m=min(r['gap_m'] for r in gaps)),indent=2))
stage.GetRootLayer().Export(str(a.output/'private_candidate.usdc'))
assert min(r['gap_m'] for r in gaps)>=-1e-7
assert all(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
           for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects')) if p.HasAPI(UsdPhysics.CollisionAPI))
entry=next(v for v in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if v['number']==a.number)
config=root/entry['scene']/'object_success.json';base_config=json.loads(config.read_text())
assert abs(base_config['ball_radius_m']-.105)<1e-8
new_config={**base_config,'ball_radius_m':radius}
assert all(new_config[k]==v for k,v in base_config.items() if k!='ball_radius_m')
folder=a.output/'scene'/str(a.number);folder.mkdir(parents=True)
stage.GetRootLayer().Export(str(folder/'initial.usdc'))
(folder/'private_scoring_config.json').write_text(json.dumps(new_config,indent=2))
variant=dict(name='g1_adapted_miniature_ball',authorization='User explicitly allowed a separate G1 adapted small-ball scene with canonical controls retained',
    canonical_radius_m=.105,canonical_mass_kg=.6,radius_m=radius,mass_kg=mass,
    mass_rule='Canonical bulk-density scaling m=0.6*(r/0.105)^3; authored assumption, not source measurement',
    inertia_rule='Isotropic solid sphere I=0.4*m*r^2; authored assumption',diagonal_inertia_kg_m2=[inertia]*3,
    baseline_replaced=False,original_motion_or_timestamps_modified=False,
    task_conditions_changed='Only geometric ball_radius_m follows the explicitly adapted physical object; all contact/time/count/speed/rebound requirements unchanged',
    source_orientation_tracking='NOT_ACCEPTED',physical_success='NOT_VALIDATED')
(folder/'fit.json').write_text(json.dumps(dict(number=a.number,
    objects=[dict(path='/World/Objects/basketball',position_m=center.tolist())],g1_ball_variant=variant,
    source_motion_or_clock_modified=False,initial_object_only_fitted=True,hand_adapter_required=True),indent=2))
assert all(sha(Path(p))==s for p,s in deps.items())
report=dict(number=a.number,status='AUTHORIZED_MINIATURE_INITIAL_GEOMETRY_CANDIDATE_NOT_PHYSICAL_SUCCESS',
    dependencies=deps,source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,
    inferred_numeric_finger_arrays_changed=False,all_wrist_references_unchanged=True,
    variant=variant,minimum_ball_robot_gap_m=min(r['gap_m'] for r in gaps),initial_ball_robot_gaps=gaps,
    finger_adapter_sha256=sha(fingers),wrist_adapter_sha256=sha(a.wrists),scene_sha256=sha(folder/'initial.usdc'),physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('dependencies','initial_ball_robot_gaps')}),flush=True)
