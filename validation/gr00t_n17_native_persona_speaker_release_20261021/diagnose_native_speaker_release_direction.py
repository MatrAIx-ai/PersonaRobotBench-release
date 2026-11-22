from pathlib import Path
import json,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");o=r/'native_persona_speaker_release_20261021';rows=[]
for d in sorted((o/'episodes').iterdir()):
 qlog=json.loads((d/'language_query_log.json').read_text());a=[]
 for q in qlog:
  i=q['inference_index'];folder=d/'policy/inferences'
  with np.load(folder/f'sensors_{i:05d}.npz') as z:cur={s:z[f'state.{s}_wrist_eef_9d'][0,0,:3] for s in ['left','right']}
  with np.load(folder/f'actions_{i:05d}.npz') as z:
   a.append({'time_s':q['time_s'],'is_release':q['instruction'].startswith('Release the button now.'),'delta_xyz_first8_m':{s:np.mean(z[f'{s}_wrist_eef_9d'][0,:8,:3]-cur[s],axis=0).tolist() for s in ['left','right']}})
 ik=json.loads((d/'ik_diagnostics.json').read_text());errors=[x['residuals'][s+'_wrist_yaw_link']['position_error_m'] for x in ik for s in ['left','right']]
 result={'trial':d.name,'max_ik_position_residual_m':max(errors),'median_ik_position_residual_m':float(np.median(errors))}
 for stage in [False,True]:
  group=[x for x in a if x['is_release']==stage];result['release' if stage else 'press']={'queries':len(group),'mean_model_delta_xyz_first8_m':{s:np.mean([x['delta_xyz_first8_m'][s] for x in group],axis=0).tolist() for s in ['left','right']}}
 rows.append(result)
(o/'model_release_direction_diagnosis.json').write_text(json.dumps({'scope':'Local pelvis coordinates, forward+X. Descriptive NN desired displacements, not proof of semantics or successful execution. Current-state pose inputs unchanged.','rows':rows},indent=2));print(json.dumps(rows,indent=2))
