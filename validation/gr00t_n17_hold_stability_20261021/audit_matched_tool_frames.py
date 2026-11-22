import sys,json,hashlib
from pathlib import Path
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.kinematics import KinematicModel
from persona_robot_bench.gr00t_n17.policy import JOINT_GROUPS,wrist_state
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"matched_tool_frame_probe_20261021";plan=json.loads((out/"plan.json").read_text());source=Path(plan["source_episode"]);model=KinematicModel.load(source/"kinematics.json");rows=[]
for index in plan["input_indices"]:
 with np.load(source/"policy/inferences"/f"sensors_{index:05d}.npz") as z:base={k:z[k].copy() for k in z.files}
 original=json.loads((source/"policy/inferences"/f"inference_{index:05d}.json").read_text());names=[n for ns in JOINT_GROUPS.values() for n in ns];q=[float(x) for group in JOINT_GROUPS for x in base["state."+group][0,0]];measured={"robot":{"joint_names":names,"joint_positions_rad":q}}
 for angle in plan["tool_y_degrees"]:
  d=out/f"input{index:03d}_tool{angle}";receipt=json.loads((d/"inference_00000.json").read_text());meta=json.loads((d/"model_receipt.json").read_text());errors=[]
  if receipt["inference_seed"]!=1000+index or receipt["instruction"]!=original["instruction"]:errors.append("seed or prompt changed")
  if meta["model_revision"]!="2fc962b973bccdd5d8ce4f67cc63b264d6886495" or receipt["code_revision"]!="dac54b313160c201c450f97df0fd74ebd379c892":errors.append("model or code changed")
  for kind in ["sensors","actions"]:
   if hashlib.sha256((d/receipt[kind+"_file"]).read_bytes()).hexdigest()!=receipt[kind+"_sha256"]:errors.append("evidence "+kind)
  with np.load(d/"sensors_00000.npz") as z:
   for key,value in base.items():
    if key in ["state.left_wrist_eef_9d","state.right_wrist_eef_9d"]:
     side="left" if ".left_" in key else "right";expected=wrist_state(model,measured,side,angle)
     if not np.array_equal(z[key][0,0,:3],value[0,0,:3]):errors.append("wrist position changed")
     if not np.allclose(z[key][0,0],expected,rtol=0,atol=5e-7):errors.append("tool transform")
    elif not np.array_equal(z[key],value):errors.append("unrelated input changed "+key)
  rows.append({"index":index,"tool_y_deg":angle,"errors":errors})
result={"passed":all(not row["errors"] for row in rows),"requests":len(rows),"scope":"Same RGB, joints, wrist positions, prompt and random seed across counterfactual tool rotations; model pins and evidence hashes checked. Does not establish physical training-frame calibration.","rows":rows};(out/"audit.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
