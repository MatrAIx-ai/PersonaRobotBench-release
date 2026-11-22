"""Freeze morphology scale by licensed subject template, independent of clips/tasks.

Raw source and robot arrays are never written. A whole-scene coordinate
adapter must use the same fixed subject scale for body, hands and props.
This is not a physical-success certificate or an observed scene dimension.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from pxr import Usd,UsdPhysics
from interaction_geometry import joint_graph,forward_kinematics
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
licensed=r/'data/private/arctic47_authorized_20261019';src=Path('/dev/shm/robobench_repair50_resume_20261020/smplx_source47_v3');meta=licensed/'human_motion_data/meta/misc.json';metadata=json.loads(meta.read_text())
row=next(x for x in json.loads((r/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==606);asset=r/row['scene']/'initial.usda';stage=Usd.Stage.Open(str(asset));_,graph=joint_graph(stage)
graph=[j for j in graph if '/left_hand/' not in j[1] and '/right_hand/' not in j[1]]
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in stage.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
names=[j[2] for j in graph if j[5] and '_hand_' not in j[2]];low,high=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
q=np.clip(np.zeros(len(names)),low+1e-7,high-1e-7);fk=forward_kinematics(np.eye(4),graph,dict(zip(names,q)))
robot_length=float(np.mean([np.linalg.norm(fk[f'/World/Robot/{s}_shoulder_roll_link'][:3,3]-fk[f'/World/Robot/{s}_elbow_link'][:3,3])+np.linalg.norm(fk[f'/World/Robot/{s}_elbow_link'][:3,3]-fk[f'/World/Robot/{s}_wrist_yaw_link'][:3,3]) for s in ('left','right')]))
dependencies={str(f):sha(f) for f in (meta,asset,Path(__file__))};subjects={};samples=[]
for number in range(454,501):
 decodefile=src/str(number)/'source_decode.json';bodyfile=src/str(number)/'source_body_geometry.npz';decode=json.loads(decodefile.read_text());assert sha(bodyfile)==decode['output_sha256'];subject=decode['user_id'];gender=metadata[subject]['gender'];template=licensed/'human_motion_data/meta/subject_vtemplates'/f'{subject}.obj';model=licensed/'body_models/smplx_v1_1/models/smplx'/f'SMPLX_{gender.upper()}.npz'
 assert sha(template)==decode['subject_template_sha256'] and sha(model)==decode['model_sha256']
 dependencies.update({str(f):sha(f) for f in (decodefile,bodyfile,template,model)})
 if subject not in subjects:
  vertices=np.asarray([list(map(float,line.split()[1:4])) for line in template.read_text().splitlines() if line.startswith('v ')],dtype=np.float32);assert vertices.shape==(10475,3)
  with np.load(model,allow_pickle=False) as z:regressor=z['J_regressor'].copy()
  assert regressor.shape[1]==len(vertices) and regressor.dtype!=object
  rest=regressor@vertices;lengths=[float(np.linalg.norm(rest[s]-rest[e])+np.linalg.norm(rest[e]-rest[w])) for s,e,w in ((16,18,20),(17,19,21))];human_length=float(np.median(lengths));scale=robot_length/human_length
  subjects[subject]=dict(subject_template_sha256=decode['subject_template_sha256'],model_sha256=decode['model_sha256'],robot_arm_length_m=robot_length,subject_rest_arm_length_m=human_length,uniform_coordinate_scale=scale,calibration='Released subject template, zero shape/expression, official SMPL-X joint regressor; no action frames or outcomes fit the scale')
 with np.load(bodyfile,allow_pickle=False) as z:human=z['smplx_joints_world_m'];clock=z['target_times_seconds'];assert hashlib.sha256(clock.tobytes()).hexdigest()==decode['original_archive_clock_sha256']
 lengths=np.stack([np.linalg.norm(human[:,s]-human[:,e],axis=1)+np.linalg.norm(human[:,e]-human[:,w],axis=1) for s,e,w in ((16,18,20),(17,19,21))],axis=1);clip_scale=robot_length/float(np.median(lengths));fixed=subjects[subject]['uniform_coordinate_scale']
 samples.append(dict(id=number,user_id=subject,frames=len(clock),clip_median_scale=clip_scale,fixed_subject_scale=fixed,absolute_scale_difference=abs(clip_scale-fixed),source_file_unchanged=True))
assert all(sha(Path(f))==h for f,h in dependencies.items())
a.output.mkdir(parents=True,exist_ok=False);(a.output/'calibrator_snapshot.py').write_bytes(Path(__file__).read_bytes());report=dict(status='COMPLETED_FIXED_SUBJECT_REST_MORPHOLOGY_CALIBRATION_NOT_TASK_ACCEPTANCE',dependencies=dependencies,subjects=subjects,samples=samples,source_motion_and_timestamps_modified=False,object_goals_or_success_thresholds_used=False,all_future_scene_components_share_transform=True,physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(subjects=len(subjects),clips=len(samples),maximum_absolute_clip_vs_rest_scale_difference=max(x['absolute_scale_difference'] for x in samples),physical_success='NOT_VALIDATED')),flush=True)
