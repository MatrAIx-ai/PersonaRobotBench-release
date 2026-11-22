import sys,json,hashlib
from pathlib import Path
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.gr00t_n17.policy import RemotePolicy,JOINT_GROUPS,wrist_state,tool_y_transform
from persona_robot_bench.kinematics import KinematicModel
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");source=r/"simple_task_sweep_20261021/episodes/task002_B_short_h8_rate2_s30_seed100";out=r/"matched_tool_frame_probe_20261021";out.mkdir(exist_ok=False);model=KinematicModel.load(source/"kinematics.json")
plan={"scope":"Counterfactual input-only probe, not robot rollouts or success-rate evidence. For each measured input, RGB/joints/prompt/inference seed identical across 0/-90/+90 tool-Y transforms; only wrist-state rotation differs. Joint/EEF prediction agreement is not true calibration.","source_episode":str(source),"input_indices":[0,40,80],"tool_y_degrees":[0,-90,90],"inference_seed_rule":"1000 + source input index, identical across tool transforms","source_commit":__import__("subprocess").check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()};(out/"plan.json").write_text(json.dumps(plan,indent=2));rows=[]
for index in plan["input_indices"]:
 sensor=source/"policy/inferences"/f"sensors_{index:05d}.npz";receipt=json.loads((sensor.parent/f"inference_{index:05d}.json").read_text());assert hashlib.sha256(sensor.read_bytes()).hexdigest()==receipt["sensors_sha256"]
 with np.load(sensor) as z:base={k:z[k].copy() for k in z.files}
 names=[n for ns in JOINT_GROUPS.values() for n in ns];q=[float(x) for group in JOINT_GROUPS for x in base["state."+group][0,0]];measured={"robot":{"joint_names":names,"joint_positions_rad":q}}
 for angle in plan["tool_y_degrees"]:
  d=out/f"input{index:03d}_tool{angle}";policy=RemotePolicy("http://127.0.0.1:5578",d,1000+index);obs={"video":{},"state":{}}
  for key,value in base.items():g,k=key.split(".",1);obs[g][k]=value.copy()
  for side in ["left","right"]:obs["state"][f"{side}_wrist_eef_9d"][0,0]=wrist_state(model,measured,side,angle)
  key=policy.metadata["modalities"]["language"]["modality_keys"][0];obs["language"]={key:[[receipt["instruction"]]]};actions,_=policy.get_action(obs);errors={side:[] for side in ["left","right"]}
  for i in range(8):
   joints={n:float(v) for group,ns in JOINT_GROUPS.items() for n,v in zip(ns,actions[group][0,i])}
   for side in errors:
    T=model.fk(joints,f"{side}_wrist_yaw_link")@tool_y_transform(angle);value=actions[f"{side}_wrist_eef_9d"][0,i].astype(float);a=value[3:6];b=value[6:9];a/=np.linalg.norm(a);b-=np.dot(a,b)*a;b/=np.linalg.norm(b);rotation=np.stack([a,b,np.cross(a,b)]);degrees=float(np.degrees(np.arccos(np.clip((np.trace(T[:3,:3].T@rotation)-1)/2,-1,1))));errors[side].append([float(np.linalg.norm(T[:3,3]-value[:3])),degrees])
  rows.append({"source_input_index":index,"tool_y_deg":angle,"seed":1000+index,"source_sensor_sha256":receipt["sensors_sha256"],"model_revision":policy.metadata["model_revision"],"mean_error":{side:{"position_m":float(np.mean(np.asarray(e)[:,0])),"rotation_deg":float(np.mean(np.asarray(e)[:,1]))} for side,e in errors.items()}})
result={"scope":plan["scope"],"model_requests":len(rows),"rows":rows};(out/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
