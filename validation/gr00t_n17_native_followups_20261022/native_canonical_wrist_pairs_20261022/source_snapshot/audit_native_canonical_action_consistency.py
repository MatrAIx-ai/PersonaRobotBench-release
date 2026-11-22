from pathlib import Path
import sys,json,numpy as np
from scipy.spatial.transform import Rotation
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.kinematics import KinematicModel
from persona_robot_bench.gr00t_n17.policy import JOINT_GROUPS
out=r/"native_canonical_wrist_pairs_20261022";rows=[]
for d in sorted((out/"episodes").iterdir()):
 model=KinematicModel.load(d/"kinematics.json");position=[];angles=[];hand={s:[] for s in ["left","right"]}
 # Snapshot only fully written inference receipts; do not touch running output files.
 receipts=sorted((d/"policy/inferences").glob("inference_*.json"))
 for receipt in receipts:
  x=json.loads(receipt.read_text())
  with np.load(d/"policy/inferences"/x["actions_file"]) as a:
   for i in range(8):
    q={n:float(a[k][0,i,j]) for k,names in JOINT_GROUPS.items() for j,n in enumerate(names)}
    for side in ["left","right"]:
     t=model.fk(q,side+"_wrist_yaw_link");v=a[side+"_wrist_eef_9d"][0,i];b=v[3:6].astype(float);b/=np.linalg.norm(b);c=v[6:9].astype(float);c-=b*np.dot(b,c);c/=np.linalg.norm(c);rot=np.stack([b,c,np.cross(b,c)])
     position.append(float(np.linalg.norm(t[:3,3]-v[:3])));angles.append(float(Rotation.from_matrix(t[:3,:3]@rot.T).magnitude()));hand[side].append(a[side+"_hand"][0,i].tolist())
 rows.append({"trial":d.name,"snapshot_requests":len(receipts),"joint_FK_vs_EEF_position_m":{"median":float(np.median(position)),"max":float(np.max(position))},"joint_FK_vs_EEF_rotation_rad":{"median":float(np.median(angles)),"max":float(np.max(angles))},"predicted_hands_mean":{s:np.mean(v,axis=0).tolist() for s,v in hand.items()}})
result={"scope":"Snapshot diagnostic of independent decoded joint and EEF predictions, first8actionsteps. Disagreement is model output consistency evidence, not proof which interface matches exact training convention. No simulator targets or score are changed.","rows":rows};(out/"action_consistency_snapshot.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
