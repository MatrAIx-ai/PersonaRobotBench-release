import json,subprocess,time
from pathlib import Path
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"hold_replication_ablation_20261021";handle=Path("/proc/1360497")
while handle.exists():
 try:cmd=(handle/"cmdline").read_bytes().decode()
 except FileNotFoundError:break
 if "run_hold_replication_ablation.py" not in cmd:break
 time.sleep(5)
try:
 plan=json.loads((out/"plan.json").read_text());assert len(plan["trials"])==4
 for t in plan["trials"]:assert json.loads((out/"episodes"/t["id"] /"process_exit.json").read_text())["returncode"]==0
 for name in ["score_hold_replication_ablation.py","audit_hold_replication_ablation.py","verify_replication_physical_batch.py"]:
  print("RUN "+name,flush=True);subprocess.run([str(r/"video-env/bin/python"),str(r/name)],check=True)
 score=json.loads((out/"gesture_summary.json").read_text());native=json.loads((out/"native_physical_summary.json").read_text());audit=json.loads((out/"pd_semantic_audit.json").read_text());nmap={x["trial"]:x for x in native["rows"]};rows=[]
 for x in score["rows"]:rows.append({"trial":x["trial"],"joint_based_strict_success":x["success"],"native_physical_strict_success":nmap[x["trial"]]["native_physical_semantic_success"],"consistent":x["success"]==nmap[x["trial"]]["native_physical_semantic_success"]})
 result={"status":"ready_for_manual_review","audits_passed":audit["passed"],"scope":"Automatically checked evidence, not a goal completion claim. Candidate successes still require original-video inspection and new-seed replication.","rows":rows,"consistent_candidates":sum(x["joint_based_strict_success"] and x["native_physical_strict_success"] and x["consistent"] for x in rows)}
except Exception as e:
 result={"status":"postprocess_error","error":repr(e)}
(out/"review_readiness.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
