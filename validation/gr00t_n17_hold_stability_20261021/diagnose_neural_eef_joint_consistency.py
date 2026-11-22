import sys,json
from pathlib import Path
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.kinematics import KinematicModel
from persona_robot_bench.gr00t_n17.policy import JOINT_GROUPS,tool_y_transform
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");results=[]
for name,tool in [("task002_B_position_native",0),("task002_B_joint_minus90",-90),("task002_B_joint_plus90",90)]:
 d=r/"adapter_exploration_20261021/episodes"/name;model=KinematicModel.load(d/"kinematics.json");errors={side:{"position":[],"rotation_deg":[]} for side in ["left","right"]}
 for p in sorted((d/"policy/inferences").glob("actions_*.npz")):
  with np.load(p) as actions:
   for i in range(8):
    q={n:float(v) for group,names in JOINT_GROUPS.items() for n,v in zip(names,actions[group][0,i])}
    for side in errors:
     T=model.fk(q,f"{side}_wrist_yaw_link")@tool_y_transform(tool);eef=actions[f"{side}_wrist_eef_9d"][0,i].astype(float);a=eef[3:6];b=eef[6:9];a/=np.linalg.norm(a);b-=np.dot(a,b)*a;b/=np.linalg.norm(b);R=np.stack([a,b,np.cross(a,b)]);cosine=np.clip((np.trace(T[:3,:3].T@R)-1)/2,-1,1)
     errors[side]["position"].append(float(np.linalg.norm(T[:3,3]-eef[:3])));errors[side]["rotation_deg"].append(float(np.degrees(np.arccos(cosine))))
 summary={side:{k:{"median":float(np.median(values)),"p90":float(np.quantile(values,.9)),"samples":len(values)} for k,values in metrics.items()} for side,metrics in errors.items()};results.append({"case":name,"input_tool_y_deg":tool,"model_output_self_consistency":summary})
out={"scope":"Cross-head self-consistency of neural predictions, not paired training data or actual execution error. Raw predicted joints (before limits) FK compared to same-step decoded neural EEF; first eight actions/call. These outputs share conditioning and need not be exactly kinematically constrained. Cannot establish true training-frame calibration.","rows":results};(r/"neural_eef_joint_consistency.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
