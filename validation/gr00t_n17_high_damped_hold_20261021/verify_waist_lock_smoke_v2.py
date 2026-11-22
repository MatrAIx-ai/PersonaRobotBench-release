import json
from pathlib import Path
import numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");d=r/"locked_waist_hold_smoke_v2";v=json.loads((d/"report.json").read_text());assert v["status"]=="completed" and v["physics_steps"]==360 and v["model_inferences"]==9
with np.load(d/"robot_motion.npz") as z:
 names=z["joint_names"].tolist();ids=[names.index(f"waist_{name}_joint") for name in ["yaw","roll","pitch"]];maximum=float(np.max(abs(z["joint_positions_rad"][:,ids])))
model=json.loads((d/"kinematics.json").read_text());limits={name:{"lower_deg":row["lower_deg"],"upper_deg":row["upper_deg"]} for name,row in model["joints"].items() if name in ["waist_yaw_joint","waist_roll_joint","waist_pitch_joint"]};assert all(x["lower_deg"]==x["upper_deg"]==0 for x in limits.values());assert maximum<.001
result={"scope":"Three-second fixed-waist integration only, excluded from task-success rates","status":v["status"],"physics_steps":360,"model_inferences":9,"maximum_measured_waist_abs_rad":maximum,"extracted_physical_limits":limits};(d/"waist_lock_validation.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
