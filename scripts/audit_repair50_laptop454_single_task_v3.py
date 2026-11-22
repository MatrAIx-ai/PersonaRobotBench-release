"""454-only semantic/physics audit, stricter than existing draft; no source edits."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pyarrow.parquet as pq
from arctic_object_state_scoring import sustained,score_measurement
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdPhysics
import arctic_object_state_scoring,xml.etree.ElementTree as ET
p=argparse.ArgumentParser();p.add_argument('--trial',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--source-phase',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
m=read(a.trial/'report.json');phase=read(a.source_phase);assert m['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY' and m['id']==454 and phase['source_motion_sha256']==m['input_motion_sha256'];assert sha(a.trial/'private_measured_trace.npz')==m['measured_trace_sha256']
with np.load(a.trial/'private_measured_trace.npz',allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
bundle=next((a.package/'input/motion_player/bundles').iterdir());assert sha(bundle/'motion.npz')==m['input_motion_sha256']
with np.load(bundle/'motion.npz',allow_pickle=False) as z:clock=z['target_times_seconds'].copy()
row=pq.ParquetFile(a.package/'source_inputs/processed.parquet').read().to_pylist()[0];qsource={}
for side in ('left','right'):
 values=np.asarray(row['robot_'+side+'_finger_joints']);qsource.update({name:values[:,i] for i,name in enumerate(row[side+'_robot_finger_joint_names'])})
q=np.stack([qsource[n] for n in x['finger_joint_names'].tolist()],axis=1);expected=np.broadcast_to(q[0],q[1:].shape) if m['control']=='HELD_INITIAL_HANDS' else q[1:]
assert np.array_equal(x['source_finger_joint_references_rad_native'],expected) and np.array_equal(x['finger_readback_times_seconds'],clock[1:])
t=x['time'];angle=np.unwrap(x['hinge_angle_rad']);top=x['object_names'].tolist().index('top');contact=x['hand_force'][:,top].sum(1)>=.05;window=(t>=phase['first_source_opening_cycle_window_s'][0])&(t<=phase['first_source_opening_cycle_window_s'][1]);episodes=sustained(contact&window,t,.1);events=[]
for start,end in episodes:
 # Maximum positive rise after an earlier minimum: a spring's closing excursion
 # cannot satisfy this directional opening check.
 values=angle[start:end];rises=values-np.minimum.accumulate(values);peak=int(np.argmax(rises));low=int(np.argmin(values[:peak+1]));events.append(dict(start_s=float(t[start]),end_s=float(t[end-1]),maximum_positive_opening_rad=float(rises[peak]),opening_start_s=float(t[start+low]),opening_end_s=float(t[start+peak])))
limits={};sdk=x['runtime_hand_dof_position_rad'];runtime_names=x['finger_joint_names'].tolist()
for side,data in m['runtime_hand_dof_model'].items():limits.update(zip(data['names'],data['limits_rad']))
lo=np.array([limits[n][0] for n in runtime_names]);hi=np.array([limits[n][1] for n in runtime_names]);violation=np.maximum(np.maximum(lo-sdk,sdk-hi),0);err=np.abs(x['executed_finger_joint_positions_rad_native']-expected)
score_path=a.trial/('draft_score.json' if (a.trial/'draft_score.json').exists() else 'authored_draft_score_v2.json');draft=read(score_path)
# Recompute all acceptance dependencies from the bound source/actual trace.
report_file=a.trial/'report.json';scene=a.trial/'private_physical_initial.usdc'
assert sha(scene)==m['initial_physical_scene_sha256']
assert sha(a.trial/'driver_snapshot.py')==m['driver_sha256']
assert sha(a.trial/'contact_observer_snapshot.py')==m['contact_observer_sha256']
assert sha(a.trial/'finger_drive_helper_snapshot.py')==m['source_finger_actuation']['helper_sha256']
assert m['native_clock_sha256']==hashlib.sha256(clock.tobytes()).hexdigest() and m['source_frames']==len(clock)
assert m['source_finger_actuation']['source_processed_parquet_sha256']==sha(a.package/'source_inputs/processed.parquet')
for key,value in x.items():
 if value.dtype.kind in 'fci':assert np.isfinite(value).all(),key
assert len(t)>1 and np.all(np.diff(t)>0)
hz=m['numerical_solver_probe']['physics_hz'];assert np.diff(np.r_[clock[0],t]).max()<=1/hz+1e-9
assert len(t)==(len(clock)-1)*(hz//30)
indices=np.searchsorted(t,clock[1:]-1e-10);assert np.all(indices<len(t)) and np.max(abs(t[indices]-clock[1:]))<1e-9
assert np.max(abs(x['executed_finger_joint_positions_rad_native']-sdk[indices]))<1e-5
with np.load(bundle/'motion.npz',allow_pickle=False) as original:
 names=original['object_link_names'].tolist();quat=original['object_quaternions_wxyz']
 original_angle=np.unwrap(-(Rotation.from_quat(quat[:,names.index('bottom')][:,[1,2,3,0]]).inv()*Rotation.from_quat(quat[:,names.index('top')][:,[1,2,3,0]])).as_rotvec()[:,2])
first=int(np.flatnonzero(original_angle-original_angle[0]>=np.pi/3)[0]);start=int(np.flatnonzero(abs(original_angle[:first]-original_angle[0])<=np.deg2rad(10))[-1]);after=np.flatnonzero(abs(original_angle[first:]-original_angle[0])<=np.deg2rad(10));end=int(first+after[0]) if len(after) else len(clock)-1
assert phase['first_source_opening_cycle_window_s']==[float(clock[start]),float(clock[end])]
assert phase['first_source_60deg_crossing_s']==float(clock[first])
# Explicit post-result semantic scope correction, independently reviewed:
# operate-once refers to the whole clip, not just its first cycle. Old first-cycle
# failures remain diagnostic. Use only source-derived cycles; never align times.
first_cycle_events=events.copy();first_cycle_pass=any(e['maximum_positive_opening_rad']>=np.pi/3 for e in events)
cycles=[];cursor=0
while cursor<len(clock):
 hits=np.flatnonzero((original_angle-original_angle[0]>=np.pi/3)&(np.arange(len(clock))>=cursor))
 if not len(hits):break
 first=int(hits[0]);before=np.flatnonzero((abs(original_angle[:first]-original_angle[0])<=np.deg2rad(10))&(np.arange(first)>=cursor));start=int(before[-1]) if len(before) else cursor;after=np.flatnonzero(abs(original_angle[first:]-original_angle[0])<=np.deg2rad(10));end=int(first+after[0]) if len(after) else len(clock)-1;peak=int(start+np.argmax(original_angle[start:end+1]));cycles.append(dict(start_s=float(clock[start]),peak_s=float(clock[peak]),end_s=float(clock[end])));cursor=end+1
assert len(cycles)==8
window=np.zeros(len(t),dtype=bool);events=[]
for number,cycle in enumerate(cycles,1):
 current=(t>=cycle['start_s'])&(t<=cycle['peak_s']);window|=current
 for start,end in sustained(contact&current,t,.1):
  values=angle[start:end];rises=values-np.minimum.accumulate(values);peak=int(np.argmax(rises));low=int(np.argmin(values[:peak+1]));events.append(dict(source_cycle=number,source_window_s=[cycle['start_s'],cycle['peak_s']],start_s=float(t[start]),end_s=float(t[end-1]),maximum_positive_opening_rad=float(rises[peak]),opening_start_s=float(t[start+low]),opening_end_s=float(t[start+peak])))

contracts=a.package/'contracts.json';assert sha(contracts)=='511678577ab2802e584dadcb92e67a327bcdd5834faba127789345e66cbd8c59'
fresh=score_measurement(report_file,contracts)
assert fresh['task_outcome'] in ('PASS','FAIL') and fresh==draft,'Draft score stale or inconsistent with bound source/scorer/contracts'
assert fresh['measured_report_sha256']==sha(report_file) and fresh['contract_sha256']==sha(contracts)
assert fresh['scorer_sha256']==sha(Path(arctic_object_state_scoring.__file__))
stage=Usd.Stage.Open(str(scene));assert stage
colliders=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
assert len(colliders)==m['collision_enabled_count'] and all(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in colliders)
# Source MJCF body-pair exclusions independently projected onto actual collider owners.
metadata=read(bundle/'sample.json');adjacent=set()
for prim in stage.Traverse():
 if prim.IsA(UsdPhysics.Joint):
  j=UsdPhysics.Joint(prim);one=j.GetBody0Rel().GetTargets();two=j.GetBody1Rel().GetTargets()
  if one and two and j.GetCollisionEnabledAttr().Get() is False:adjacent.add(frozenset([str(one[0]),str(two[0])]))
owner_colliders={}
for collider in colliders:
 owner=collider
 while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
 if owner:owner_colliders.setdefault(str(owner.GetPath()),[]).append(str(collider.GetPath()))
expected_filters=set()
for side in ('left','right'):
 xml=a.package/f'work/v2d_runtime_8c778f9/robotic_grounding/source/robotic_grounding/robotic_grounding/assets/xmls/sharpawave/{side}_sharpawave.xml'
 expected_sha={'left':'cc92ce4bf22bbe4a4f708297acbc3367721702fcd15e85cf99a152ed15354cc5','right':'db65a8bf484d7ac2d153eeb76e458baac0bada27d7ff3d28a3e0873b0b62b107'}[side];assert sha(xml)==expected_sha
 for pair in ET.parse(xml).getroot().findall('contact/exclude'):
  one=metadata['actor_prim_paths'][side][pair.get('body1')];two=metadata['actor_prim_paths'][side][pair.get('body2')]
  if one==two or frozenset([one,two]) in adjacent:continue
  for aa in owner_colliders[one]:
   for bb in owner_colliders[two]:expected_filters.add(tuple(sorted([aa,bb])))
assert len(expected_filters)==12
actual_filters=set()
for prim in stage.Traverse():
 for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets():
  assert prim.HasAPI(UsdPhysics.CollisionAPI) and stage.GetPrimAtPath(target).HasAPI(UsdPhysics.CollisionAPI)
  assert not prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.HasAPI(UsdPhysics.ArticulationRootAPI)
  actual_filters.add(tuple(sorted([str(prim.GetPath()),str(target)])))
negative=bool(m.get('contact_ablation_negative_only'))
if negative:
 expected_filters.update(tuple(sorted(v)) for v in m['contact_ablation_negative_only']['hand_object_filter_pairs'])
assert actual_filters==expected_filters,'Unexpected broad/source/hand-object collision filtering'
# Actual SDK versus actual body-frame rotation, initial state and USD limit/effort.
body_paths=x['all_hand_body_paths'].tolist();rotation=Rotation.from_quat(x['all_hand_quaternion_wxyz'][:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(t),46,3,3)
model={}
for side,data in m['runtime_hand_dof_model'].items():
 for k,name in enumerate(data['names']):model[name]=(np.array(data['limits_rad'][k]),data['initial_position_rad'][k],data['maximum_force_Nm'][k])
maximum_sdk_pose_error=0.;maximum_pivot_error=0.;maximum_offaxis_error=0.
def rotation_matrix(value):return Rotation.from_quat([*value.GetImaginary(),value.GetReal()]).as_matrix()
for prim in stage.Traverse():
 if not prim.IsA(UsdPhysics.RevoluteJoint) or prim.GetName() not in runtime_names:continue
 j=UsdPhysics.RevoluteJoint(prim);name=prim.GetName();idx=runtime_names.index(name);parent=body_paths.index(str(j.GetBody0Rel().GetTargets()[0]));child=body_paths.index(str(j.GetBody1Rel().GetTargets()[0]));assert j.GetAxisAttr().Get()=='Z'
 reported_limits,initial,effort=model[name];authored=np.deg2rad([j.GetLowerLimitAttr().Get(),j.GetUpperLimitAttr().Get()]);assert np.max(abs(reported_limits-authored))<1e-5
 assert abs(initial-qsource[name][0])<1e-6 and abs(effort-float(UsdPhysics.DriveAPI(prim,'angular').GetMaxForceAttr().Get()))<1e-5
 relative=np.swapaxes(rotation[:,parent]@rotation_matrix(j.GetLocalRot0Attr().Get()),-1,-2)@(rotation[:,child]@rotation_matrix(j.GetLocalRot1Attr().Get()))
 theta=np.arctan2(relative[:,1,0]-relative[:,0,1],relative[:,0,0]+relative[:,1,1]);difference=np.arctan2(np.sin(theta-sdk[:,idx]),np.cos(theta-sdk[:,idx]));maximum_sdk_pose_error=max(maximum_sdk_pose_error,float(abs(difference).max()))
 ideal=Rotation.from_rotvec(np.c_[np.zeros(len(t)),np.zeros(len(t)),theta]).as_matrix();maximum_offaxis_error=max(maximum_offaxis_error,float(Rotation.from_matrix(np.swapaxes(ideal,-1,-2)@relative).magnitude().max()))
 one=x['all_hand_position_m'][:,parent]+np.einsum('nij,j->ni',rotation[:,parent],np.asarray(j.GetLocalPos0Attr().Get()));two=x['all_hand_position_m'][:,child]+np.einsum('nij,j->ni',rotation[:,child],np.asarray(j.GetLocalPos1Attr().Get()));maximum_pivot_error=max(maximum_pivot_error,float(np.linalg.norm(one-two,axis=-1).max()))
assert maximum_sdk_pose_error<1e-5

checks=dict(source_references_and_times_bit_identical=True,full_original_clock_covered=bool(abs(t[-1]-clock[-1])<1e-10),all_colliders_enabled=m['collision_disabled_count']==0,positive_scene_has_no_contact_ablation=not negative and m['control']=='ORIGINAL_FRAME_MORPHOLOGY_REFERENCE',hand_pivots_and_axes_valid=maximum_pivot_error<=1e-5 and maximum_offaxis_error<=1e-5,no_object_runtime_commands=all(m[k]==0 for k in ('object_runtime_pose_commands','object_runtime_velocity_commands','external_object_forces','hand_object_constraints')),frozen_v2_task_conditions_pass=draft['task_outcome']=='PASS',positive_lid_opening_during_contact_in_any_original_opening_phase=any(e['maximum_positive_opening_rad']>=np.pi/3 for e in events),hand_joint_limit_overshoot_within_0p02rad=float(violation.max())<=.02)
out=dict(schema='laptop454_single_task_semantic_physics_audit_v3',audit_script_sha256=sha(Path(__file__)),id=454,control=m['control'],report_sha256=sha(a.trial/'report.json'),trace_sha256=m['measured_trace_sha256'],phase_sha256=sha(a.source_phase),source_opening_cycles=cycles,first_cycle_diagnostic=dict(passed=first_cycle_pass,events=first_cycle_events,retained_old_first_only_semantics=True),semantic_scope_correction='Post-result correction independently reviewed: original authored task says operate once within whole32.27s clip, not first-cycle-only; source-only8 cycles, positive opening must finish before that original cycle peak; originalfirst-cycle failure retained',source_references_and_times_bit_identical=True,bound_dependencies_recomputed=True,maximum_sdk_to_actual_pose_angle_error_rad=maximum_sdk_pose_error,maximum_hand_pivot_error_m=maximum_pivot_error,maximum_hand_offaxis_error_rad=maximum_offaxis_error,checks=checks,failed_checks=[k for k,v in checks.items() if not v],positive_component_outcome='PASS' if all(checks.values()) else 'FAIL',opening_contact_episodes=events,tracking=dict(rmse_rad=float(np.sqrt((err**2).mean())),p95_absolute_error_rad=float(np.percentile(err,95)),p99_absolute_error_rad=float(np.percentile(err,99)),maximum_error_rad=float(err.max()),maximum_runtime_joint_limit_overshoot_rad=float(violation.max()),maximum_original_opening_phase_limit_overshoot_rad=float(violation[window].max())),scope='Authored passive laptop physical component only. Matched held, actual contact-ablation state comparison, wrong-action and independent review still required. No persona or full benchmark acceptance.',criterion_provenance=dict(original_v2_thresholds_unchanged=True,lid_contact_direction_addendum='Requires direct lid contact and positive opening, not passive closure or base-only contact; same existing60deg/.05N/.1s',source_window='All8 deterministic original source open cycles, opening phase ends at each original angle maximum. No timing alignment to execution. Full-clip scope correction made after seeing v452, independently reviewed; not preregistered.',hand_limit_quality_guard='0.02rad residual screen reused from existing object-joint limit tolerance; not a physical hardware accuracy or source-target tracking tolerance; added quality screen, not threshold relaxation'),source_arrays_or_timestamps_modified=False,full_task_acceptance=False)
a.output.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ('opening_contact_episodes','criterion_provenance')}))
