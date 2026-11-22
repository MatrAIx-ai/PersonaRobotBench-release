from pathlib import Path
import sys,json,hashlib,time
import numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");o=r/"native_persona_speaker_release_20261021";sys.path[:0]=[str(repo),str(repo/"tasks")]
from painter_speaker_volume.task_logic import evaluate
p=json.loads((o/"protocol.json").read_text());h=Path("/proc/1484877")
while h.exists():
 try:c=(h/"cmdline").read_bytes()
 except FileNotFoundError:break
 if b"run_native_persona_speaker_release.py" not in c:break
 time.sleep(5)
criteria=json.loads((repo/"tasks/painter_speaker_volume/config/success_criteria.json").read_text());rows=[];ids=[]
for t in p["trials"]:
 d=o/"episodes"/t["id"];assert json.loads((d/"process_exit.json").read_text())["returncode"]==0
 rep=json.loads((d/"report.json").read_text());assert rep["status"]=="completed" and rep["physics_steps"]==1440 and abs(rep["measured_physics_elapsed_s"]-12)<1e-6
 for name,digest in rep["evidence_sha256"].items():assert hashlib.sha256((d/name).read_bytes()).hexdigest()==digest
 trace=[json.loads(x) for x in (d/"native_trace.jsonl").read_text().splitlines()];assert len(trace)==1441 and all(abs(x["time_s"]-i/120)<1e-7 for i,x in enumerate(trace))
 native=json.loads((d/"native_score.json").read_text());cross={a:evaluate(trace,a,criteria) for a in "AB"};assert cross[t["persona"]]["success"]==native["success"];assert cross["B" if t["persona"]=="A" else "A"]["success"]==native["wrong_persona_success"]
 receipts=[json.loads(f.read_text()) for f in sorted((d/"policy/inferences").glob("inference_*.json"))];assert len(receipts)==rep["model_inferences"]>0
 qlog=json.loads((d/"language_query_log.json").read_text());assert len(qlog)==len(receipts)
 for i,q in enumerate(qlog):
  assert q["inference_index"]==i
  expected=t["prompt"] if q["time_s"]<t["release_prompt_at_s"] else "Release the button now. Pull both hands backward toward your own body and away from the speaker. Do not touch either button or push the speaker. Hold your hands away and leave the speaker standing still."
  assert q["instruction"]==expected and receipts[i]["instruction"]==expected
 for i,x in enumerate(receipts):
  assert x["inference_seed"]==116+i and x["model_revision"]==p["model_revision"] and x["code_revision"]=="dac54b313160c201c450f97df0fd74ebd379c892"
  for field in ["sensors","actions"]:assert hashlib.sha256((d/"policy/inferences"/x[field+"_file"]).read_bytes()).hexdigest()==x[field+"_sha256"]
  ids.append(x["request_id"])
 rows.append({"trial":t["id"],"persona":t["persona"],"action_mode":t["action_mode"],"success":native["success"],"wrong_persona_success":native["wrong_persona_success"],"checks":native["checks"],"cross_persona_checks":{a:{k:v for k,v in q.items() if k in ["success","checks","metrics","error"]} for a,q in cross.items()},"inferences":len(receipts),"button_travel_minmax_m":{b:[min(x["positions_m"][b] for x in trace),max(x["positions_m"][b] for x in trace)] for b in ["volume_down","volume_up"]},"final_volume_percent":trace[-1]["volume_percent_from_physical_switch"]})
assert len(ids)==len(set(ids))
for name,digest in p["source_sha256"].items():assert hashlib.sha256((repo/name).read_bytes()).hexdigest()==digest
assert hashlib.sha256((r/"run_native_speaker_release_episode.py").read_bytes()).hexdigest()==p["runner_sha256"]
result={"scope":"Original native task87 and original A/B evaluators. No synthetic-success credit or scoring changes.","audits_passed":True,"completed":len(rows),"native_successes":sum(x["success"] for x in rows),"live_requests":len(ids),"rows":rows};(o/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
