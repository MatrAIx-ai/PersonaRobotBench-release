import json,shutil,hashlib
from pathlib import Path
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");dest=repo/"validation/gr00t_n17_adapter_search_20261021";dest.mkdir(exist_ok=True)
cohorts=["adapter_exploration_20261021","synthetic_push_v2_20261021","synthetic_push_gentle_20261021","synthetic_push_visible_20261021","synthetic_push_no_action_v2_20261021"]
rows=[]
for c in cohorts:
 out=r/c;summary=json.loads((out/("summary.json" if c.startswith("adapter") else "synthetic_summary.json")).read_text());expected=16 if c.startswith("adapter") else (8 if c=="synthetic_push_v2_20261021" else (2 if "no_action" in c else 4));assert summary["completed"]==expected and summary.get("valid",expected)==expected
 if "no_action" not in c:
  a=json.loads((out/"exploration_audit.json").read_text());assert a["passed"]
  rows.append({"cohort":c,"episodes":expected,"successes":summary["successes"],"inferences":a["inferences"],"audit_passed":True})
 d=dest/c;d.mkdir(exist_ok=True)
 for name in ["plan.json","plan.as_launched.json","summary.json","synthetic_summary.json","exploration_audit.json","object_progress.json"]:
  if (out/name).exists():shutil.copy2(out/name,d/name)
 for p in out.glob("*_layout.json"):shutil.copy2(p,d/p.name)
 for p in out.glob("*_prompt.txt"):shutil.copy2(p,d/p.name)
for name in ["run_adapter_exploration.py","audit_adapter_exploration.py","audit_adapter_and_synthetic.py","measure_adapter_progress.py","run_synthetic_push_episode.py","synthetic_push_runner_provenance.json","run_synthetic_push_sweep.py","run_synthetic_push_no_action.py","run_synthetic_push_gentle.py","run_synthetic_push_visible_episode.py","run_synthetic_push_visible.py","score_synthetic_push.py","encode_observer_video.py","preview_synthetic_push.py","preview_native_visibility.py","adapter_raw_manifest.json","excluded_synthetic_v1_runner.py","excluded_synthetic_v1_provenance.json","excluded_synthetic_v1_launcher.py","excluded_synthetic_v1_control_launcher.py","preview_synthetic_visible_model.py"]:
 shutil.copy2(r/name,dest/name)
result={"scope":"New exploration only. Native and authored synthetic outcomes must not be pooled as benchmark success rate.","compute_host":"csci-cscidl01","model_revision":"2fc962b973bccdd5d8ce4f67cc63b264d6886495","source_commit":"208ca391a872faf9487bf7e20d58470d64410003","cohorts":rows,"model_episodes":sum(x["episodes"] for x in rows),"model_inferences":sum(x["inferences"] for x in rows),"no_action_controls":2,"excluded_attempts":"synthetic_push_20261021 and synthetic_push_no_action_20261021: initial pose write not flushed before first measurement; preserved separately, excluded."}
(dest/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
