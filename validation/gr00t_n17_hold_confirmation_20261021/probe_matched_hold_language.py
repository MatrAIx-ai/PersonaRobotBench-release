import sys,json
from pathlib import Path
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.gr00t_n17.policy import RemotePolicy,JOINT_GROUPS
from persona_robot_bench.kinematics import KinematicModel
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");source=r/"hold_confirmation_20261021/episodes/confirm_right_seed104_front";out=r/"matched_hold_language_probe_20261021";out.mkdir(exist_ok=False);model=KinematicModel.load(source/"kinematics.json");names=[n for ns in JOINT_GROUPS.values() for n in ns];low,high=model.limits(names)
prompts=[("right_a","Raise your right hand higher than your right shoulder and hold it still for two seconds."),("low","Keep both hands lowered near your waist. Do not raise either hand."),("left","Raise your left hand higher than your left shoulder and hold it still for two seconds."),("right_b","Raise your right hand higher than your right shoulder and hold it still for two seconds.")];rows=[]
for index in [0,40,80]:
 with np.load(source/"policy/inferences"/f"sensors_{index:05d}.npz") as z:base={k:z[k].copy() for k in z.files}
 outputs={};details={}
 for label,prompt in prompts:
  policy=RemotePolicy("http://127.0.0.1:5578",out/f"input{index}_{label}",3000+index);obs={"video":{},"state":{}}
  for key,value in base.items():g,k=key.split(".",1);obs[g][k]=value.copy()
  key=policy.metadata["modalities"]["language"]["modality_keys"][0];obs["language"]={key:[[prompt]]};actions,_=policy.get_action(obs);outputs[label]=np.concatenate([actions[k] for k in JOINT_GROUPS],axis=2);zdelta={side:[] for side in ["left","right"]}
  for i in range(8):
   bounded=np.clip(outputs[label][0,i],low,high);q=dict(zip(names,bounded.tolist()))
   for side in zdelta:zdelta[side].append(float(model.fk(q,f"{side}_wrist_yaw_link")[2,3]-base[f"state.{side}_wrist_eef_9d"][0,0,2]))
  details[label]={"prompt":prompt,"mean_command_fk_z_delta_m_first8":{s:float(np.mean(v)) for s,v in zdelta.items()}}
 rows.append({"source_input_index":index,"seed":3000+index,"same_right_repeat_actions_exact":bool(np.array_equal(outputs["right_a"],outputs["right_b"])),"max_joint_action_difference_vs_right":{label:float(np.max(np.abs(output-outputs["right_a"]))) for label,output in outputs.items()},"details":details})
result={"scope":"Input-only matched language probe, not physical task episodes. For each state, RGB/joints/every state channel and sampling seed fixed; prompt changes and duplicate right prompt controls determinism. Command-FK differences do not prove semantic execution.","model_queries":12,"source_episode":str(source),"rows":rows};(out/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
