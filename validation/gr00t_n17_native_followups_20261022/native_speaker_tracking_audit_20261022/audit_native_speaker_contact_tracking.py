from pathlib import Path
import sys,json,numpy as np,hashlib
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.kinematics import KinematicModel
from persona_robot_bench.gr00t_n17.policy import ARM,HAND
out=r/"native_speaker_tracking_audit_20261022";out.mkdir(exist_ok=False);rows=[]
dirs=list((r/"native_speaker_chunking_pairs_20261022/episodes").glob("*h40*"))+list((r/"native_speaker_h40_seedpairs_20261022/episodes").iterdir())
for d in sorted(dirs):
 model=KinematicModel.load(d/"kinematics.json");score=json.loads((d/"native_score.json").read_text());events=score["metrics"]["events"];onset=events[0]["onset_s"] if events else None;phases={};trace=d/"native_trace.jsonl";low,high=model.limits(HAND["right"])
 for i,line in enumerate(trace.open()):
  if i%4:continue
  x=json.loads(line)
  if "joint_targets_rad" not in x:continue
  actual=x["robot_joint_positions_rad"];target={**actual,**x["joint_targets_rad"]};a=model.fk(actual,"right_wrist_yaw_link");b=model.fk(target,"right_wrist_yaw_link");phase="no_native_press" if onset is None else ("before_press" if x["time_s"]<onset else "after_press")
  q=np.array([actual[n] for n in HAND["right"]]);phases.setdefault(phase,[]).append({"time_s":x["time_s"],"wrist_position_tracking_error_m":float(np.linalg.norm(a[:3,3]-b[:3,3])),"arm_max_joint_tracking_error_rad":max(abs(actual[n]-target[n]) for n in ARM["right"]),"hand_max_joint_tracking_error_rad":max(abs(actual[n]-target[n]) for n in HAND["right"]),"hand_max_limit_violation_rad":float(np.max(np.maximum(np.maximum(low-q,q-high),0)))})
 rows.append({"episode":str(d),"trace_sha256":hashlib.sha256(trace.read_bytes()).hexdigest(),"press_onset_s":onset,"phases":{phase:{"samples":len(values),**{key:{"median":float(np.median([z[key] for z in values])),"max":max(z[key] for z in values)} for key in values[0] if key!="time_s"}} for phase,values in phases.items()}})
result={"scope":"Read-only every4th original physics sample, actual vs logged rate-limited position target via native FK. Finger contact deflection/limits are observed, never corrected. No attribution of success or causation from these descriptive diagnostics. Original robot drives, geometry, limits, scene and scorers unchanged.","rows":rows};(out/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
