import json,sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"synthetic_raise_hand_high_damped_20261021"
spec=importlib.util.spec_from_file_location("generic",r/"audit_synthetic_lowblock.py");generic=importlib.util.module_from_spec(spec);spec.loader.exec_module(generic)
from persona_robot_bench.gr00t_n17.policy import ARM,JOINT_GROUPS
from persona_robot_bench.kinematics import KinematicModel
base=generic.audit(out);plan=json.loads((out/"plan.json").read_text());protocol=json.loads((r/"high_damped_hold_protocol.json").read_text());baseline={row["joint"]:row for row in json.loads((r/"g1_authored_drive_parameters.json").read_text())};scores=json.loads((out/"gesture_summary.json").read_text());score_by_id={row["trial"]:row for row in scores["rows"]};errors=[];rows=[]
if plan["criterion"]!=protocol["criterion"]:errors.append("prospective criterion changed")
controlled=set(ARM["left"]+ARM["right"]+JOINT_GROUPS["waist"])
for trial in plan["trials"]:
 d=out/"episodes"/trial["id"];report=json.loads((d/"report.json").read_text());drive=json.loads((d/"drive_parameters.json").read_text());local=[]
 if report["drive_tuning"]["damping_multiplier"]!=trial["drive_damping_multiplier"]:local.append("damping identity")
 if report["drive_tuning"]["derived_runner_sha256"]!=plan["runner_sha256"]:local.append("runner changed")
 if {x["joint"] for x in drive}!=controlled:local.append("drive joint set")
 for row in drive:
  original=baseline[row["joint"]]
  if not np.isclose(row["original_damping"],original["damping"],rtol=1e-6):local.append("original damping mismatch")
  if not np.isclose(row["applied_damping"],row["original_damping"]*trial["drive_damping_multiplier"],rtol=1e-6):local.append("applied damping mismatch")
  if row["stiffness_unchanged"]!=original["stiffness"] or row["max_force_unchanged"]!=original["max_force"]:local.append("stiffness or force changed")
 score=score_by_id[trial["id"]]
 if score["success"]:
  window=score["semantic_hold_window"]
  if not window or not score["original_speed_height_success"]:local.append("missing semantic hold")
  else:
   with np.load(d/"robot_motion.npz") as z:t=z["time_s"].copy();q=z["joint_positions_rad"].copy();names=z["joint_names"].tolist()
   a=int(np.argmin(abs(t-window["start_s"])));b=int(np.argmin(abs(t-window["end_s"])));model=KinematicModel.load(d/"kinematics.json");tip="right_wrist_yaw_link";shoulder="right_shoulder_pitch_link";initial=model.fk(dict(zip(names,q[0].tolist())),tip)[2,3];positions=[];above=[]
   for values in q[max(0,a-1):b+1]:
    joints=dict(zip(names,values.tolist()));p=model.fk(joints,tip)[:3,3];positions.append(p);above.append(p[2]-model.fk(joints,shoulder)[2,3])
   positions=np.asarray(positions);speed=np.linalg.norm(np.diff(positions,axis=0),axis=1)/np.diff(t[max(0,a-1):b+1]);window_positions=positions[1:] if a else positions;window_above=above[1:] if a else above
   if t[b]-t[a]<2-1e-8 or min(window_above)<.10-1e-7 or min(window_positions[:,2]-initial)<.20-1e-7 or max(speed)>.15+1e-7 or max(np.linalg.norm(window_positions-window_positions[0],axis=1))>.03+1e-7:local.append("independent raw-joint hold reconstruction failed")
 rows.append({"trial":trial["id"],"task_success":score["success"],"errors":local})
result={"passed":base["passed"] and not errors and len(rows)==4 and all(not x["errors"] for x in rows),"scope":"Generic model-input/evidence audit plus exact authored PD gains, immutable prospective criterion, and independent raw-joint reconstruction of any reported successful hold window","errors":errors,"rows":rows};(out/"pd_semantic_audit.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if not result["passed"]:sys.exit(1)
