from pathlib import Path
import json,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"synthetic_raise_hand_high_damped_20261021";rows=[]
for d in sorted((out/"episodes").iterdir()):
 with np.load(d/"physical_links.npz") as z:t=z["time_s"].copy();pos=z["positions_world_m"].copy().astype(float);names=z["link_names"].tolist()
 w=pos[:,names.index("right_wrist_yaw_link")];shoulder=pos[:,names.index("right_shoulder_pitch_link")];speed=np.r_[np.inf,np.linalg.norm(np.diff(w,axis=0),axis=1)/np.diff(t)];eligible=(w[:,2]-shoulder[:,2]>=.1)&(w[:,2]-w[0,2]>=.2)&(speed<=.15)&(t>=20/30);start=0;best=None
 for i,good in enumerate(eligible):
  if not good:start=i+1;continue
  a=i-240
  if a<start:continue
  radius=float(max(np.linalg.norm(w[a:i+1]-w[a],axis=1)))
  if best is None or radius<best["radius_m"]:best={"start_s":float(t[a]),"end_s":float(t[i]),"radius_m":radius}
 rows.append({"trial":d.name,"best_qualified_two_second_radius":best})
(out/"physical_drift_diagnosis.json").write_text(json.dumps({"scope":"Minimum native wrist radius over all two-second windows already satisfying original height/rise/speed checks; fixed 3-cm requirement not changed.","rows":rows},indent=2));print(json.dumps(rows,indent=2))
