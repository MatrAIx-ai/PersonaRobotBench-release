"""Add read-only all-hand substep pose recording; retain every existing field."""
from pathlib import Path
import argparse,json,hashlib,ast,difflib
p=argparse.ArgumentParser();p.add_argument('--scripts',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
base=a.scripts/'measure_repair50_arctic_source_colliders_isaac.py'
target=a.scripts/'measure_repair50_arctic_source_colliders_fullhands_isaac.py'
assert not target.exists() and not a.output.exists()
original=base.read_text();text=original
replacements=[
 ("    sim=omni.physx.get_physx_simulation_interface();maximum_error=0.;maximum_q_error=0.;maximum_palm_error=0.;maximum_palm_q_error=0.",
  "    trace['all_hand_position_m']=[];trace['all_hand_quaternion_wxyz']=[]\n    report['full_hand_pose_measurement']={'scope':'All source hand rigid bodies at every physics substep','source':'Actual tensor pose readback, not FK or commanded poses'}\n    sim=omni.physx.get_physx_simulation_interface();maximum_error=0.;maximum_q_error=0.;maximum_palm_error=0.;maximum_palm_q_error=0."),
 ("            observed_hand_p,observed_hand_q=all_hand_observer.get_world_poses();observed_hand_r=Rotation.from_quat(observed_hand_q[:,[1,2,3,0]]).as_matrix()",
  "            observed_hand_p,observed_hand_q=all_hand_observer.get_world_poses();observed_hand_r=Rotation.from_quat(observed_hand_q[:,[1,2,3,0]]).as_matrix()\n            trace['all_hand_position_m'].append(observed_hand_p.copy());trace['all_hand_quaternion_wxyz'].append(observed_hand_q.copy())"),
 ("    arrays={key:np.asarray(value) for key,value in trace.items()};arrays['object_names']=np.array(object_names)",
  "    arrays={key:np.asarray(value) for key,value in trace.items()};arrays['object_names']=np.array(object_names)\n    arrays['all_hand_body_paths']=np.array(observer_paths)")]
for old,new in replacements:
    assert text.count(old)==1,old
    text=text.replace(old,new)
ast.parse(text);target.write_text(text)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a.output.write_text(json.dumps(dict(base_sha256=sha(base),derived_sha256=sha(target),
    physics_changes=False,additional_tensor_pose_queries=0,source_motion_or_timestamps_modified=False,
    patch=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=base.name,tofile=target.name))),indent=2))
print(json.dumps(dict(status='READ_ONLY_FULL_HAND_POSE_OBSERVER_DERIVED',sha256=sha(target))))
