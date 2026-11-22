import sys,json,hashlib
from pathlib import Path
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.kinematics import KinematicModel
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"synthetic_raise_hand_high_damped_20261021";plan=json.loads((out/"plan.json").read_text());rows=[]
for trial in plan["trials"]:
 d=out/"episodes"/trial["id"]
 if not (d/"process_exit.json").exists():continue
 report=json.loads((d/"report.json").read_text());errors=[]
 if report["status"]!="completed" or json.loads((d/"process_exit.json").read_text())["returncode"]!=0:errors.append("incomplete")
 if report["benchmark_commit"]!=plan["base_commit"]:errors.append("source changed")
 for n,sha in report.get("evidence_sha256",{}).items():
  if hashlib.sha256((d/n).read_bytes()).hexdigest()!=sha:errors.append("evidence "+n)
 if errors:rows.append({"trial":trial["id"],"valid":False,"errors":errors});continue
 model=KinematicModel.load(d/"kinematics.json")
 with np.load(d/"robot_motion.npz") as z:q=z["joint_positions_rad"].copy();times=z["time_s"].copy();names=z["joint_names"].tolist()
 side=trial["side"];tip=f"{side}_wrist_yaw_link";shoulder=f"{side}_shoulder_pitch_link";w=[];shoulder_z=[];other_w=[];other_shoulder_z=[];other="right" if side=="left" else "left"
 for sample in q:
  joints=dict(zip(names,sample.tolist()));w.append(model.fk(joints,tip)[:3,3]);shoulder_z.append(model.fk(joints,shoulder)[2,3]);other_w.append(model.fk(joints,f"{other}_wrist_yaw_link")[:3,3]);other_shoulder_z.append(model.fk(joints,f"{other}_shoulder_pitch_link")[2,3])
 w=np.asarray(w);shoulder_z=np.asarray(shoulder_z);speed=np.r_[np.inf,np.linalg.norm(np.diff(w,axis=0),axis=1)/np.diff(times)];above=w[:,2]-shoulder_z;rise=w[:,2]-w[0,2]
 eligible=(above>=.10)&(rise>=.20)&(speed<=.15)&(times>=20/30)
 start=None;best=(0.0,None,None)
 for i,good in enumerate(eligible):
  if good:
   if start is None:start=i
   duration=float(times[i]-times[start])
   if duration>best[0]:best=(duration,float(times[start]),float(times[i]))
  else:start=None
 initially_satisfied=bool(above[0]>=.1 and rise[0]>=.2)
 original_success=best[0]>=2.0 and not initially_satisfied
 semantic_window=None;run_start=0;window_steps=round(2.0/float(np.median(np.diff(times))))
 for i,good in enumerate(eligible):
  if not good:
   run_start=i+1
   continue
  start_idx=i-window_steps
  if start_idx<run_start:continue
  radius=float(np.max(np.linalg.norm(w[start_idx:i+1]-w[start_idx],axis=1)))
  if radius<=plan["criterion"]["semantic_hold_max_radius_m"] and times[i]-times[start_idx]>=2.0-1e-8:
   semantic_window={"start_s":float(times[start_idx]),"end_s":float(times[i]),"maximum_wrist_radius_m":radius,"maximum_speed_mps":float(max(speed[start_idx:i+1])),"minimum_above_shoulder_m":float(min(above[start_idx:i+1])),"minimum_rise_m":float(min(rise[start_idx:i+1]))}
   break
 success=original_success and semantic_window is not None
 np.savez_compressed(d/"gesture_measured_metrics.npz",time_s=times,wrist_position_pelvis_m=w,shoulder_height_pelvis_m=shoulder_z,wrist_speed_mps=speed,eligible=eligible)
 rows.append({"trial":trial["id"],"valid":True,"success":bool(success),"original_speed_height_success":bool(original_success),"semantic_hold_window":semantic_window,"initially_satisfied":initially_satisfied,"longest_hold_s":best[0],"hold_start_s":best[1],"hold_end_s":best[2],"maximum_above_shoulder_m":float(max(above)),"maximum_rise_m":float(max(rise)),"other_arm_maximum_above_shoulder_m":float(np.max(np.asarray(other_w)[:,2]-other_shoulder_z)),"other_arm_maximum_rise_m":float(np.max(np.asarray(other_w)[:,2]-other_w[0][2])),"inferences":report["model_inferences"],"metrics_sha256":hashlib.sha256((d/"gesture_measured_metrics.npz").read_bytes()).hexdigest(),"native_score_excluded":True,"errors":errors})
result={"scope":plan["scope"],"criterion":plan["criterion"],"completed":len(rows),"valid":sum(x["valid"] for x in rows),"successes":sum(x.get("success",False) for x in rows),"rows":rows};(out/"gesture_summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
