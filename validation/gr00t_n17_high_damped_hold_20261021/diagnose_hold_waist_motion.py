import sys,json
from pathlib import Path
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.kinematics import KinematicModel
from persona_robot_bench.gr00t_n17.policy import JOINT_GROUPS
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"synthetic_raise_hand_damped_20261021";rows=[]
for d in sorted((out/"episodes").iterdir()):
 if "damping16.0" not in d.name:continue
 with np.load(d/"robot_motion.npz") as z:q=z["joint_positions_rad"].copy();times=z["time_s"].copy();names=z["joint_names"].tolist()
 with np.load(d/"gesture_measured_metrics.npz") as z:w=z["wrist_position_pelvis_m"].copy();height=z["shoulder_height_pelvis_m"].copy()
 model=KinematicModel.load(d/"kinematics.json");waist_ids=[names.index(n) for n in JOINT_GROUPS["waist"]];mid=[]
 for i in range(1,len(q)):
  v=q[i].copy();v[waist_ids]=q[i-1,waist_ids];mid.append(model.fk(dict(zip(names,v.tolist())),"right_wrist_yaw_link")[:3,3])
 mid=np.asarray(mid);dt=np.diff(times);arm=(mid-w[:-1])/dt[:,None];waist=(w[1:]-mid)/dt[:,None];total=np.diff(w,axis=0)/dt[:,None];mask=(w[1:,2]-height[1:]>=.1)&(w[1:,2]-w[0,2]>=.2)
 rows.append({"trial":d.name,"samples_at_height":int(sum(mask)),"median_norm_mps":{"total":float(np.median(np.linalg.norm(total[mask],axis=1))),"arm_with_previous_waist":float(np.median(np.linalg.norm(arm[mask],axis=1))),"waist_residual":float(np.median(np.linalg.norm(waist[mask],axis=1)))},"vector_sum_max_error_mps":float(np.max(np.abs(arm+waist-total)))})
result={"scope":"Exact discrete FK velocity decomposition of measured joints; waist contribution is a mathematical residual after changing arms with previous-frame waist. Nonlinear interactions and vector cancellation mean norm components need not sum; not a new motion or success criterion.","rows":rows};(r/"hold_waist_motion_decomposition.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
