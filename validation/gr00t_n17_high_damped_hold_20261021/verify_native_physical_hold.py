import argparse,json,sys
from pathlib import Path
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.kinematics import KinematicModel,quat_to_matrix
p=argparse.ArgumentParser();p.add_argument("episode",type=Path);p.add_argument("--side",choices=["left","right"],default="right");args=p.parse_args();d=args.episode
with np.load(d/"physical_links.npz") as z:t=z["time_s"].copy();pos=z["positions_world_m"].copy();rot=z["orientations_world_wxyz"].copy();link_names=z["link_names"].tolist()
with np.load(d/"robot_motion.npz") as z:qt=z["time_s"].copy();q=z["joint_positions_rad"].copy();names=z["joint_names"].tolist()
assert np.array_equal(t,qt) and np.all(np.diff(t)>0);assert len(t)==len(pos)==len(q)
wi=link_names.index(f"{args.side}_wrist_yaw_link");si=link_names.index(f"{args.side}_shoulder_pitch_link");pi=link_names.index("pelvis");w=pos[:,wi].astype(float);shoulder=pos[:,si].astype(float);speed=np.r_[np.inf,np.linalg.norm(np.diff(w,axis=0),axis=1)/np.diff(t)];above=w[:,2]-shoulder[:,2];rise=w[:,2]-w[0,2];eligible=(above>=.1)&(rise>=.2)&(speed<=.15)&(t>=20/30);start=0;window=None;hold=0;steps=round(2/float(np.median(np.diff(t))))
for i,good in enumerate(eligible):
 if not good:start=i+1;continue
 hold=max(hold,float(t[i]-t[start]));a=i-steps
 if a<start:continue
 radius=float(max(np.linalg.norm(w[a:i+1]-w[a],axis=1)))
 if window is None and t[i]-t[a]>=2-1e-8 and radius<=.03:
  window={"start_s":float(t[a]),"end_s":float(t[i]),"max_radius_m":radius,"max_speed_mps":float(max(speed[a:i+1])),"min_above_shoulder_m":float(min(above[a:i+1])),"min_rise_m":float(min(rise[a:i+1]))}
model=KinematicModel.load(d/"kinematics.json");fk_errors=[]
for i,values in enumerate(q):
 joints=dict(zip(names,values.tolist()));predicted=quat_to_matrix(rot[i,pi])@model.fk(joints,f"{args.side}_wrist_yaw_link")[:3,3]+pos[i,pi];fk_errors.append(float(np.linalg.norm(predicted-w[i])))
result={"scope":"Native physics link observations on the same unmodified 120 Hz trajectory; direct world wrist/shoulder geometry, speed and bounded 2-second hold; no observations added to neural inputs.","samples":len(t),"sample_times_match_robot_joint_recording":True,"native_physical_semantic_success":window is not None,"qualifying_window":window,"longest_speed_height_hold_s":hold,"fk_to_physical_wrist_error_m":{"median":float(np.median(fk_errors)),"maximum":float(max(fk_errors))},"pelvis_max_translation_from_initial_m":float(max(np.linalg.norm(pos[:,pi]-pos[0,pi],axis=1)))};(d/"native_physical_hold_analysis.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
