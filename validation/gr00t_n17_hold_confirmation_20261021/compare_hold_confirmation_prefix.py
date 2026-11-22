from pathlib import Path
import json,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");old=r/"hold_replication_ablation_20261021/episodes/raise_right_free_seed102/policy/inferences";new=r/"hold_confirmation_20261021/episodes/confirm_right_seed102_original/policy/inferences";rows=[]
for i in range(24):
 a=old/f"inference_{i:05d}.json";b=new/f"inference_{i:05d}.json"
 if not b.exists():break
 x=json.loads(a.read_text());y=json.loads(b.read_text());same={}
 for kind in ["sensors","actions"]:
  with np.load(old/x[kind+"_file"]) as p,np.load(new/y[kind+"_file"]) as q:same[kind]=all(np.array_equal(p[k],q[k]) for k in p.files)
 rows.append({"index":i,"new_live_request_id":x["request_id"]!=y["request_id"],"same_seed":x["inference_seed"]==y["inference_seed"],"arrays_exact":same,"inference_wall_s":y["inference_wall_s"]})
result={"scope":"Read-only early-prefix reproducibility check; not a full-trajectory or task success claim. Arrays compared rather than ZIP-container hashes.","calls_checked":len(rows),"unique_request_ids":all(x["new_live_request_id"] for x in rows),"all_seeds_equal":all(x["same_seed"] for x in rows),"exact_sensor_calls":sum(x["arrays_exact"]["sensors"] for x in rows),"exact_action_calls":sum(x["arrays_exact"]["actions"] for x in rows),"rows":rows};(r/"hold_confirmation_20261021/early_prefix_check.json").write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))
