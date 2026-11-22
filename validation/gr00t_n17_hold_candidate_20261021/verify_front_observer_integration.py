from pathlib import Path
import json,hashlib,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");a=r/"hold_replication_ablation_20261021/episodes/raise_right_free_seed102/policy/inferences/sensors_00000.npz";b=r/"front_review_hold_smoke/policy/inferences/sensors_00000.npz";rows=[]
with np.load(a) as old,np.load(b) as new:
 assert set(old.files)==set(new.files)
 for key in old.files:
  x=old[key].astype(float);y=new[key].astype(float);rows.append({"input":key,"same_shape":x.shape==y.shape,"max_abs_difference":float(np.max(np.abs(x-y))),"mean_abs_difference":float(np.mean(np.abs(x-y)))})
with np.load(r/"front_review_hold_smoke/front_review_frames.npz") as f,np.load(r/"front_review_hold_smoke/overview_frames.npz") as o:assert np.array_equal(f["time_s"],o["time_s"]);front_shape=list(f["frames"].shape)
report=json.loads((r/"front_review_hold_smoke/report.json").read_text());assert report["physics_steps"]==360 and report["model_inferences"]==9 and report["status"]=="completed"
for n,sha in report["evidence_sha256"].items():assert hashlib.sha256((r/"front_review_hold_smoke"/n).read_bytes()).hexdigest()==sha
result={"scope":"First-input comparison only; different renderer GPU (original3, preflight1). Extra front camera is not in model modality keys; clock/evidence checks passed. Not a full-rollout equivalence claim.","collision_settings":report["collision_settings"],"front_recording_shape":front_shape,"physics_steps":360,"model_queries_excluded":9,"rows":rows};(r/"front_observer_integration_check.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
