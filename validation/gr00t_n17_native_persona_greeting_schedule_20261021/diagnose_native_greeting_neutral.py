from pathlib import Path
import json,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");o=r/"native_persona_greeting_schedule_20261021";rows=[];target=np.array([0,0,.1,0]);keys=['right_shoulder_pitch_joint','right_shoulder_roll_joint','right_elbow_joint','right_wrist_roll_joint']
for d in sorted((o/'episodes').iterdir()):
 with np.load(d/'robot_motion.npz') as z:
  names=z['joint_names'].tolist();idx=[names.index(k) for k in keys];tm=z['time_s'];mask=tm<8;qs=z['joint_positions_rad'][mask][:,idx];cmd=z['commanded_targets_rad'][mask][:,idx]
  result={'trial':d.name,'scope':'Diagnostic only; first neutral-stage samples, no score change','joints':keys}
  for label,a in [('physical',qs),('commanded',cmd)]:
   e=np.abs(a-target);i=int(np.argmin(e.max(axis=1)));result[label]={'closest_max_joint_error_rad':float(e[i].max()),'time_s':float(tm[mask][i]),'closest_joint_values_rad':a[i].tolist(),'fraction_all4_within_native_tolerance':float(np.mean(np.all(e<=.18,axis=1)))}
  result['median_abs_physical_command_error_rad']=np.median(np.abs(qs-cmd),axis=0).tolist();rows.append(result)
(o/'neutral_diagnosis.json').write_text(json.dumps({'rows':rows},indent=2));print(json.dumps(rows,indent=2))
