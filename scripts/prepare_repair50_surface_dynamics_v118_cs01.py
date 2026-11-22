"""Prepare opt-in dynamic trials even when the limited static model rejects.

Preserve raw failed hypotheses. Derive only unobserved right-finger references
from source categories, preserving the audited left references and all wrists.
The ball gets an initial translation and zero twist, never runtime actuation.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter
from audit_initial_prop_overlaps import solid_points
from convex_signed_distance_coal import convex
from sphere_convex_contact import query
from fit_racket_scene_objects import matrix_pose

p=argparse.ArgumentParser()
p.add_argument('--number',type=int,choices=[606,607],required=True)
p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--baseline-fingers',type=Path,required=True)
p.add_argument('--wrists',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
root=Path(__file__).resolve().parents[1]
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number)
baseline,base_record=load_adapter(a.baseline_fingers,source,digest,a.number)
raw=json.loads((a.candidate/'report.json').read_text())
assert raw['number']==a.number and raw['source_motion_sha256']==digest
assert raw['minimum_ball_gap_m']>=-1e-7
assert raw['maximum_robot_clearance_penalty_m']<=1e-7
assert raw['radius_m']==.105 and abs(raw['mass_kg']-.6)<1e-6
candidate,candidate_record=load_adapter(a.candidate/'finger_adapter.json',source,digest,a.number)
deps={str(f):sha(f) for f in (motion,a.baseline_fingers,a.wrists,a.candidate/'report.json',a.candidate/'finger_adapter.json')}
for name in ('derive_repair50_category_fingers_cs01.py','prepare_repair50_source_initial_pose_v83_cs01.py',
             'inferred_finger_adapter.py','sphere_convex_contact.py','convex_signed_distance_coal.py'):
    path=root/'scripts'/name;deps[str(path)]=sha(path)
    (a.output/(name+'.snapshot')).write_bytes(path.read_bytes())
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
initial={**baseline[0],**{n:v for n,v in candidate[0].items() if n.startswith('right_')}}
initial_file=a.output/'initial_finger_template.json'
initial_file.write_text(json.dumps(dict(schema='inferred-dex3-constant-v1',number=a.number,observed=False,
    source_motion_sha256=digest,original_timestamp_sha256=hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
    finger_positions_rad=initial,scope='Inferred initial right-hand surface-contact hypothesis; static model rejected; no task acceptance'),indent=2))
subprocess.run([sys.executable,str(root/'scripts/derive_repair50_category_fingers_cs01.py'),
    '--number',str(a.number),'--initial-adapter',str(initial_file),'--output',str(a.output/'categories')],check=True)
record=json.loads((a.output/'categories/finger_adapter.json').read_text())
for n in record['finger_positions_rad']:
    if n.startswith('left_'):record['finger_positions_rad'][n]=[r[n] for r in baseline]
controller_keys=('finger_drive_preload_rad','dynamic_finger_hands','finger_drive_gain_units',
                 'finger_drive_stiffness','finger_drive_damping','articulated_physical_hand',
                 'authored_finger_contact_material')
assert all(k in base_record for k in controller_keys if k!='finger_drive_preload_rad')
record.update({k:base_record[k] for k in controller_keys if k in base_record})
# New explicit experimental control profile: the geometry solves actual initial
# joint angles. Do not silently add the parent's unmodeled preload at runtime.
record['finger_drive_preload_rad']={}
record['controller_profile_delta']=dict(finger_drive_preload_rad=dict(
    parent=base_record.get('finger_drive_preload_rad',{}),current={}),
    reason='Zero preload makes the audited initial angles equal commanded physical drive targets; no source or body edit',
    other_existing_controller_parameters_changed=False)

record.update(preserved_left_native_references=True,preserved_left_parent_sha256=sha(a.baseline_fingers),
    scope='Opt-in contact replay, not a replacement source motion; right categories only, source left references preserved',
    static_model_status='REJECTED_PARENT_DIAGNOSTIC_NOT_DYNAMIC_TASK_EVIDENCE',
    source_body_and_wrist_references_modified=False,physical_success='NOT_VALIDATED')
fingers=a.output/'finger_adapter.json';fingers.write_text(json.dumps(record,indent=2))
refs,_=load_adapter(fingers,source,digest,a.number)
assert all(refs[k][n]==baseline[k][n] for n in initial if n.startswith('left_') for k in range(len(refs)))
assert all(refs[0][n]==initial[n] for n in initial)
times=source['target_times_seconds']
rates=max(float(np.max(abs(np.diff([r[n] for r in refs]))/np.diff(times))) for n in initial)
assert rates<=6.+1e-8
subprocess.run([sys.executable,str(root/'scripts/prepare_repair50_source_initial_pose_v83_cs01.py'),
    '--number',str(a.number),'--wrists',str(a.wrists),'--fingers',str(fingers),
    '--output',str(a.output/'preview')],check=True)
stage=Usd.Stage.Open(str(a.output/'preview/initial.usdc'));cache=UsdGeom.XformCache()
ball=stage.GetPrimAtPath('/World/Objects/basketball')
sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere))
old_center=np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3]
center=np.asarray(raw['ball_center_world_m'])
m=np.asarray(cache.GetLocalToWorldTransform(ball)).T.copy();m[:3,3]+=center-old_center
matrix_pose(ball,m)
api=UsdPhysics.RigidBodyAPI(ball);api.CreateVelocityAttr(Gf.Vec3f(0,0,0));api.CreateAngularVelocityAttr(Gf.Vec3f(0,0,0))
assert not api.GetKinematicEnabledAttr().Get()
assert abs(UsdGeom.Sphere(sphere).GetRadiusAttr().Get()-.105)<1e-8
assert abs(UsdPhysics.MassAPI(ball).GetMassAttr().Get()-.6)<1e-6
cache=UsdGeom.XformCache();gaps=[]
for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not v.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is False:continue
    owner=v
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    pose=np.asarray(cache.GetLocalToWorldTransform(owner)).T
    vertices=(solid_points(v,cache)-pose[:3,3])@pose[:3,:3]
    gap,n,point=query(convex(vertices),pose,.105,center)
    gaps.append(dict(path=str(v.GetPath()),owner=str(owner.GetPath()),gap_m=gap))
assert min(r['gap_m'] for r in gaps)>=-1e-7
objects=[v for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects')) if v.HasAPI(UsdPhysics.CollisionAPI)]
assert objects and all(UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is not False for v in objects)
row=next(r for r in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if r['number']==a.number)
config=root/row['scene']/'object_success.json'
assert abs(json.loads(config.read_text())['ball_radius_m']-.105)<1e-8
deps[str(config)]=sha(config)
folder=a.output/'scene'/f'{a.number:03d}';folder.mkdir(parents=True)
stage.GetRootLayer().Export(str(folder/'initial.usdc'))
(folder/'private_scoring_config.json').write_bytes(config.read_bytes())
(folder/'fit.json').write_text(json.dumps(dict(number=a.number,
    objects=[dict(path='/World/Objects/basketball',position_m=center.tolist())],
    initial_object_only_fitted=True,hand_adapter_required=True,physical_success='NOT_VALIDATED',
    source_motion_or_clock_modified=False,canonical_radius_m=.105,canonical_mass_kg=.6,
    initial_object_twist='ZERO_BOTH_SOURCE_AND_HELD_CONTROLS'),indent=2))
assert all(sha(Path(f))==s for f,s in deps.items())
report=dict(number=a.number,status='INITIAL_GEOMETRY_CLEAR_FULL_NATIVE_GEOMETRY_AND_PHYSICS_REQUIRED',
    dependencies=deps,source_motion_sha256=digest,source_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),
    source_arrays_or_timestamps_modified=False,all_wrist_references_unchanged=True,left_finger_references_unchanged=True,
    right_finger_category_inference='High-confidence source category precedence, missing carry; maximum6rad/s',
    maximum_native_finger_rate_rad_s=rates,initial_ball_robot_gaps=gaps,
    minimum_ball_robot_gap_m=min(r['gap_m'] for r in gaps),finger_adapter_sha256=sha(fingers),
    wrist_adapter_sha256=sha(a.wrists),canonical_scoring_sha256=sha(config),
    scene_sha256=sha(folder/'initial.usdc'),parent_static_model_success=False,physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('dependencies','initial_ball_robot_gaps')}),flush=True)
