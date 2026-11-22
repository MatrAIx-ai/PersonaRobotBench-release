from pathlib import Path
import json,subprocess,os
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"synthetic_raise_hand_high_damped_20261021";plan=json.loads((out/"plan.json").read_text());rows=[]
for t in plan["trials"]:
 d=out/"episodes"/t["id"];assert json.loads((d/"process_exit.json").read_text())["returncode"]==0
 subprocess.run([str(r/"video-env/bin/python"),str(r/"verify_native_physical_hold.py"),str(d)],check=True)
 rows.append({"trial":t["id"],**json.loads((d/"native_physical_hold_analysis.json").read_text())})
(out/"native_physical_summary.json").write_text(json.dumps({"scope":"Direct native physics links; same prospective strict hold thresholds","rows":rows,"successes":sum(x["native_physical_semantic_success"] for x in rows)},indent=2))
