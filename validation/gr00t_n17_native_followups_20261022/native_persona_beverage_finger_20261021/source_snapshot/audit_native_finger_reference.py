from pathlib import Path
import sys,json,hashlib
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path[:0]=["/run/user/1761608726/personarobotbench_gr00t_20261019",str(repo)]
from native_finger_reference import derive_reference
from persona_robot_bench.kinematics import KinematicModel,pose_matrix
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");o=r/'native_persona_beverage_h1_20261021';rows=[]
for d in sorted((o/'episodes').iterdir()):
 model=KinematicModel(derive_reference(json.loads((d/'kinematics.json').read_text())));errors={s:[] for s in ['left','right']};fixed={};n=0
 for line in (d/'native_trace.jsonl').open():
  row=json.loads(line);links=row.get('link_poses')
  if not links:continue
  byname={p.rsplit('/',1)[-1]:v for p,v in links.items()};root=byname['pelvis'];inv=np.linalg.inv(pose_matrix(root['position'],root['orientation_wxyz']));q=row['joints'];n+=1
  for side in errors:
   name=f'{side}_finger_base_reference';b=byname[f'{side}_hand_palm_link'];position=np.mean([byname[f'{side}_hand_{finger}_0_link']['position'] for finger in ['index','middle']],axis=0);native=inv@pose_matrix(position,b['orientation_wxyz']);palm=model.fk(q,name);wrist=model.fk(q,f'{side}_wrist_yaw_link');delta=np.linalg.inv(wrist)@palm
   if side not in fixed:fixed[side]=delta.tolist()
   errors[side].append({'position_m':float(np.linalg.norm(native[:3,3]-palm[:3,3])),'rotation_matrix_max':float(np.max(np.abs(native[:3,:3]-palm[:3,:3])))})
 rows.append({'trial':d.name,'native_pose_samples':n,'wrist_to_finger_reference_fixed_transforms':fixed,'maximum_native_vs_fk_error':{side:{key:max(x[key] for x in es) for key in ['position_m','rotation_matrix_max']} for side,es in errors.items()},'source_kinematics_sha256':hashlib.sha256((d/'kinematics.json').read_bytes()).hexdigest(),'source_native_trace_sha256':hashlib.sha256((d/'native_trace.jsonl').read_bytes()).hexdigest()})
result={'scope':'Read-only morphology/coordinate audit using original native index/middle attachment midpoint and measured physical body poses. No source motions, commanded targets, scores or model inputs modified. This confirms physical mapping only; training EEF reference equivalence remains unknown. A future palm-reference adapter must remain an explicit hypothesis with original wrist baseline preserved.','rows':rows};(o/'physical_finger_reference_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({'rows':[{'trial':x['trial'],'samples':x['native_pose_samples'],'errors':x['maximum_native_vs_fk_error']} for x in rows]},indent=2))
