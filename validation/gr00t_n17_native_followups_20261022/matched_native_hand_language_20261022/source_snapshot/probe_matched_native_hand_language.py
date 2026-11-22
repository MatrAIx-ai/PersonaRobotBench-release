from pathlib import Path
import sys,json,hashlib,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.gr00t_n17.policy import RemotePolicy
out=r/"matched_native_hand_language_20261022";out.mkdir(exist_ok=False);source=r/"native_canonical_wrist_pairs_20261022/episodes/task018_A_joint_canonical_seed118/policy/inferences";rows=[]
prompts=[("pick_teal","Pick up the teal bottle with your left hand. Close your fingers and thumb firmly around it, lift it and place it upright on the turquoise pad."),("left_close","Close your LEFT hand into a fist. Curl the left index and middle fingers toward the palm and oppose the thumb."),("right_close","Close your RIGHT hand into a fist. Curl the right index and middle fingers toward the palm and oppose the thumb."),("open","Open both hands fully. Extend your fingers and release any held object."),("left_close_repeat","Close your LEFT hand into a fist. Curl the left index and middle fingers toward the palm and oppose the thumb.")]
for index in [0,60]:
 src=source/f"sensors_{index:05d}.npz"
 with np.load(src) as z:base={k:z[k].copy() for k in z.files}
 actions={};details={}
 for label,prompt in prompts:
  p=RemotePolicy("http://127.0.0.1:5578",out/f"input{index}_{label}",21000+index);obs={g:{k.split(".",1)[1]:v.copy() for k,v in base.items() if k.startswith(g+".")} for g in ["video","state"]};obs["language"]={p.metadata["modalities"]["language"]["modality_keys"][0]:[[prompt]]};a,_=p.get_action(obs);actions[label]=a
  rec=json.loads((p.out/"inference_00000.json").read_text());assert rec["inference_wall_s"]>0
  for field in ["sensors","actions"]:assert hashlib.sha256((p.out/rec[field+"_file"]).read_bytes()).hexdigest()==rec[field+"_sha256"]
  with np.load(p.out/rec["sensors_file"]) as z:assert all(np.array_equal(z[k],v) for k,v in base.items())
  details[label]={"prompt":prompt,"hand_first8_mean_rad":{side:np.mean(a[side+"_hand"][0,:8],axis=0).tolist() for side in ["left","right"]},"hand_whole40_max_abs_rad":{side:float(np.max(np.abs(a[side+"_hand"]))) for side in ["left","right"]}}
 duplicate=all(np.array_equal(actions["left_close"][k],actions["left_close_repeat"][k]) for k in actions["left_close"]);assert duplicate
 rows.append({"source":str(src),"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),"exact_duplicate_control":duplicate,"details":details})
result={"scope":"10 input-only language counterfactuals using exact native-task RGB/state snapshots and fixed seeds/weights. Diagnostic only, no physical motion, native success or persona credit.","audits_passed":True,"rows":rows};(out/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
