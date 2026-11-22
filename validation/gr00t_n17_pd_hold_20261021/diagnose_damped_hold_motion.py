import sys,json
from pathlib import Path
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.kinematics import KinematicModel
from persona_robot_bench.gr00t_n17.policy import JOINT_GROUPS
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"synthetic_raise_hand_damped_20261021";rows=[]
for d in sorted((out/"episodes").iterdir()):
 with np.load(d/"gesture_measured_metrics.npz") as z:t=z["time_s"].copy();w=z["wrist_position_pelvis_m"].copy();shoulder=z["shoulder_height_pelvis_m"].copy();speed=z["wrist_speed_mps"].copy()
 with np.load(d/"robot_motion.npz") as z:q=z["joint_positions_rad"].copy();cmd=z["commanded_targets_rad"].copy();names=z["joint_names"].tolist()
 m=KinematicModel.load(d/"kinematics.json");target=np.asarray([m.fk(dict(zip(names,v.tolist())),"right_wrist_yaw_link")[:3,3] for v in cmd]);target_speed=np.r_[0,np.linalg.norm(np.diff(target,axis=0),axis=1)/np.diff(t)];height=(w[:,2]-shoulder>=.1)&(w[:,2]-w[0,2]>=.2)&(t>=20/30);best=0;start=None
 for i,v in enumerate(height):
  if v:
   if start is None:start=i
   best=max(best,float(t[i]-t[start]))
  else:start=None
 mask=height & np.isfinite(speed);active=[i for i,n in enumerate(names) if n in JOINT_GROUPS["right_arm"]]
 row={"trial":d.name,"height_only_total_s":float(sum(height)*np.median(np.diff(t))),"longest_height_only_s":best,"at_height_measured_speed_mps_percentiles":np.quantile(speed[mask],[.1,.5,.9]).tolist() if any(mask) else [],"at_height_target_fk_speed_mps_percentiles":np.quantile(target_speed[mask],[.1,.5,.9]).tolist() if any(mask) else [],"right_arm_tracking_rmse_rad":float(np.sqrt(np.mean((q[:,active]-cmd[:,active])**2))),"at_height_wrist_target_error_m_median":float(np.median(np.linalg.norm(w[mask]-target[mask],axis=1))) if any(mask) else None};rows.append(row)
result={"scope":"Read-only executed measured FK vs commanded-target FK, same native clock. Target-FK motion is a diagnostic, never a substituted trajectory.","rows":rows};(out/"hold_motion_diagnosis.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
