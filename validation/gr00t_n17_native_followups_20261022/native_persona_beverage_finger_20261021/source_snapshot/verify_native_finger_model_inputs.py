from pathlib import Path
import sys,json
import numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path[:0]=[str(r),str(repo)]
from persona_robot_bench.kinematics import KinematicModel
from native_finger_policy import JOINT_GROUPS,tool_y_transform
o=r/'native_persona_beverage_finger_20261021';assert json.loads((o/'summary.json').read_text())['audits_passed'];p=json.loads((o/'protocol.json').read_text());rows=[]
for t in p['trials']:
 d=o/'episodes'/t['id'];model=KinematicModel.load(d/'kinematics.json');errors=[];offsets=[]
 baseline=json.loads((d/'kinematics.baseline.json').read_text());derived=json.loads((d/'kinematics.json').read_text())
 assert all(derived['joints'][k]==v for k,v in baseline['joints'].items())
 assert set(derived['joints'])-set(baseline['joints'])=={f'{side}_finger_base_reference_fixed' for side in ['left','right']}
 for side in ['left','right']:
  expected=(np.asarray(baseline['joints'][f'{side}_hand_index_0_joint']['local_pos0'])+np.asarray(baseline['joints'][f'{side}_hand_middle_0_joint']['local_pos0']))/2
  assert np.array_equal(np.asarray(derived['joints'][f'{side}_finger_base_reference_fixed']['local_pos0']),expected)
 for f in sorted((d/'policy/inferences').glob('sensors_*.npz')):
  with np.load(f) as z:
   q={n:float(v) for group,ns in JOINT_GROUPS.items() for n,v in zip(ns,z['state.'+group][0,0])}
   for side in ['left','right']:
    palm=model.fk(q,f'{side}_finger_base_reference');pose=palm@tool_y_transform(-90);expected=np.r_[pose[:3,3],pose[:2,:3].reshape(-1)].astype(np.float32);actual=z[f'state.{side}_wrist_eef_9d'][0,0];errors.append(float(np.max(np.abs(expected-actual))));offsets.append(float(np.linalg.norm(palm[:3,3]-model.fk(q,f'{side}_wrist_yaw_link')[:3,3])))
 assert max(errors)<1e-5 and min(offsets)>.1
 detail={'trial':t['id'],'checked_eef_inputs':len(errors),'maximum_input_vs_native_palm_fk_scalar_error':max(errors),'physical_finger_reference_wrist_distance_minmax_m':[min(offsets),max(offsets)]}
 if t['action_mode']=='eef_ik_pose':
  ik=json.loads((d/'ik_diagnostics.json').read_text());assert all(set(x['residuals'])=={'left_finger_base_reference','right_finger_base_reference'} for x in ik);vals=[v['position_error_m'] for x in ik for v in x['residuals'].values()];detail['solver_position_residual_max_m']=max(vals);detail['solver_position_residual_median_m']=float(np.median(vals))
 rows.append(detail)
result={'passed':True,'scope':'Independent read-only consistency check of archived model EEF inputs against measured-joint native finger-base reference FK and matched fullpose output reference. Training-frame equivalence and task/persona success are separate, not asserted here.','rows':rows};(o/'finger_input_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
