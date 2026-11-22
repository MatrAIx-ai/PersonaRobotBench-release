from pathlib import Path
import sys,json,hashlib,time
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");o=r/"native_persona_greeting_schedule_20261021";sys.path.insert(0,str(repo))
from scripts.behavior_task_logic import BehaviorLogic
p=json.loads((o/"protocol.json").read_text());logic=BehaviorLogic(repo/"tasks/greeting")
h=Path("/proc/1455459")
while h.exists():
 try:cmd=(h/"cmdline").read_bytes()
 except FileNotFoundError:break
 if b"run_native_persona_greeting_schedule.py" not in cmd:break
 time.sleep(5)
rows=[];ids=[]
for t in p["trials"]:
 d=o/"episodes"/t["id"];assert json.loads((d/"process_exit.json").read_text())["returncode"]==0
 rep=json.loads((d/"report.json").read_text());score=json.loads((d/"native_score.json").read_text());assert rep["status"]=="completed" and rep["model_inferences"]>0 and rep["physics_steps"]==3600
 for name,digest in rep["evidence_sha256"].items():assert hashlib.sha256((d/name).read_bytes()).hexdigest()==digest
 state=json.loads((d/"final_object_state.json").read_text());cross={a:{k:v for k,v in logic.evaluate(state,a).items() if k in ["success","checks","error"]} for a in "ABC"};assert cross[t["persona"]]["success"]==score["success"]
 phases={}
 for a in "ABC":
  matched=0;start=None;done=[];targets=logic.config["behavior"]["gesture_phases"][a]
  for sample in state["_evidence"]["samples"]:
   target=targets[min(matched,len(targets)-1)];ok=all(abs(sample["joints"][k]-v)<=.18 for k,v in target.items())
   if not ok:start=None
   elif start is None:start=sample["time"]
   elif sample["time"]-start>=.25 and matched<len(targets):matched+=1;done.append(sample["time"]);start=None
  phases[a]={"matched_ordered_phases":matched,"required_phases":len(targets),"completion_times_s":done}
 receipts=[json.loads(f.read_text()) for f in sorted((d/"policy/inferences").glob("inference_*.json"))];assert len(receipts)==rep["model_inferences"]
 for i,x in enumerate(receipts):
  assert x["inference_seed"]==111+i and x["model_revision"]==p["model_revision"];ids.append(x["request_id"])
 rows.append({"trial":t["id"],"persona":t["persona"],"native_success":score["success"],"native_checks":score["checks"],"cross_persona_scores":cross,"ordered_phase_diagnostic":phases,"inferences":len(receipts)})
assert len(ids)==len(set(ids))
for name,digest in p["source_sha256"].items():assert hashlib.sha256(((r/"run_native_greeting_scheduled_episode.py") if name=="derived_runner" else repo/name).read_bytes()).hexdigest()==digest
(o/"summary.json").write_text(json.dumps({"scope":"Original task32 and exact original evaluator; phase diagnostic is descriptive only. No new synthetic success credit.","audits_passed":True,"completed":len(rows),"native_successes":sum(x["native_success"] for x in rows),"unique_live_requests":len(ids),"rows":rows},indent=2))
print(json.dumps({"completed":len(rows),"native_successes":sum(x["native_success"] for x in rows),"rows":[{"trial":x["trial"],"success":x["native_success"],"phases":x["ordered_phase_diagnostic"][x["persona"]]} for x in rows]},indent=2))
