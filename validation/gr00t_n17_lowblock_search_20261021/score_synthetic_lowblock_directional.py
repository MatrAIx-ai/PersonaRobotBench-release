import json,math,hashlib
from pathlib import Path
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019")
for cohort in ["synthetic_lowblock_directional_20261021"]:
 out=r/cohort
 if not (out/"plan.json").exists():continue
 plan=json.loads((out/"plan.json").read_text());rows=[]
 for t in plan["trials"]:
  d=out/"episodes"/t["id"]
  if not (d/"native_score.json").exists():continue
  v=json.loads((d/"report.json").read_text());a=json.loads((d/"initial_object_state.json").read_text())["glass"];b=json.loads((d/"final_object_state.json").read_text())["glass"];samples=json.loads((d/"object_motion.json").read_text());p=a["position"];q=b["position"];qw,qx,qy,qz=b["orientation_wxyz"];norm=qw*qw+qx*qx+qy*qy+qz*qz;up=1-2*(qx*qx+qy*qy)/norm;tilt=math.degrees(math.acos(max(-1,min(1,up))));forward=q[1]-p[1];side_delta=(q[0]-p[0])*(1 if t["side"]=="right" else -1);lateral=abs(q[0]-p[0]);height=abs(q[2]-p[2]);checks={"requested_side_at_least_5cm":side_delta>=.05,"forward_deviation_within_10cm":abs(forward)<=.10,"height_within_2cm":height<=.02,"upright_within_30deg":tilt<=30};errors=[]
  for name,sha in v["evidence_sha256"].items():
   if hashlib.sha256((d/name).read_bytes()).hexdigest()!=sha:errors.append("evidence "+name)
  valid=v["status"]==("sensor_smoke_ok" if t.get("no_action",False) else "completed") and json.loads((d/"process_exit.json").read_text())["returncode"]==0 and abs(v["measured_physics_elapsed_s"]-30)<1e-6 and not errors
  rows.append({"trial":t["id"],"valid":valid,"model_actions_applied":v["model_actions_applied"],"inferences":v["model_inferences"],"synthetic_success":valid and all(checks.values()),"checks":checks,"native_success_excluded":v["native_task_success"],"requested_side_displacement_m":side_delta,"side":t["side"],"forward_displacement_m":forward,"lateral_displacement_m":lateral,"height_deviation_m":height,"final_tilt_deg":tilt,"initial_position":p,"final_position":q,"maximum_displacement_m":max(math.dist(p,x["objects"]["glass"]["position"]) for x in samples),"errors":errors})
 result={"scope":plan["scope"],"planned":len(plan["trials"]),"completed":len(rows),"valid":sum(x["valid"] for x in rows),"successes":sum(x["synthetic_success"] for x in rows),"rows":rows};(out/"synthetic_summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
