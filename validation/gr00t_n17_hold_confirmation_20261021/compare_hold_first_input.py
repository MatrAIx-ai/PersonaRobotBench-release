from pathlib import Path
import numpy as np,json
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");old=r/"hold_replication_ablation_20261021/episodes/raise_right_free_seed102/policy/inferences/sensors_00000.npz";new=r/"hold_confirmation_20261021/episodes/confirm_right_seed102_original/policy/inferences/sensors_00000.npz";rows=[]
with np.load(old) as a,np.load(new) as b:
 for k in a.files:rows.append({"key":k,"max_abs_diff":float(np.max(np.abs(a[k].astype(float)-b[k].astype(float)))),"mean_abs_diff":float(np.mean(np.abs(a[k].astype(float)-b[k].astype(float))))})
(r/"hold_confirmation_20261021/first_input_difference.json").write_text(json.dumps({"scope":"Same seed and original configuration, first input only; actual rendered images need not be bitwise deterministic.","rows":rows},indent=2));print(json.dumps(rows,indent=2))
