from pathlib import Path
import sys,json
import numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path[:0]=[str(r),str(repo)]
from native_finger_policy import JointDecoder,wrist_state,JOINT_GROUPS
from persona_robot_bench.kinematics import KinematicModel
from native_finger_reference import derive_reference
source=r/'native_persona_beverage_h1_20261021/episodes/task018_A_joint_toolminus90_h1_seed118';model=KinematicModel(derive_reference(json.loads((source/'kinematics.json').read_text())));rows=[]
with np.load(source/'robot_motion.npz') as z:names=z['joint_names'].tolist();poses=[z['joint_positions_rad'][i].copy() for i in [0,1200,2400]]
with np.load(source/'policy/inferences/actions_00000.npz') as z:template={k:z[k].copy() for k in z.files}
for qv in poses:
 obs={'robot':{'joint_names':names,'joint_positions_rad':qv.tolist()}};q=dict(zip(names,qv.tolist()));actions={k:v.copy() for k,v in template.items()}
 for group,ns in JOINT_GROUPS.items():actions[group]=np.repeat(np.asarray([[q[n] for n in ns]],np.float32)[:,None,:],40,axis=1)
 for side in ['left','right']:actions[f'{side}_wrist_eef_9d']=np.repeat(wrist_state(model,obs,side,-90)[None,None,:],40,axis=1)
 decoder=JointDecoder(model,names,action_mode='eef_ik_pose',tool_y_deg=-90,execute_steps=1);out=decoder(actions,obs);error=max(abs(v-q[n]) for n,v in out[0].items());assert error<1e-4
 rows.append({'maximum_hold_roundtrip_joint_error_rad':error,'physical_ik_residuals':decoder.ik_diagnostics[0]['residuals']})
result={'scope':'CPU-only no-motion mathematical adapter roundtrip fixture, not physical action playback/model inference/task success. Original recorded measurements only read. Preserves current native palm pose through encoding/tool rotation/IK with no goal injection.','passed':True,'rows':rows};(r/'native_finger_adapter_roundtrip.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
