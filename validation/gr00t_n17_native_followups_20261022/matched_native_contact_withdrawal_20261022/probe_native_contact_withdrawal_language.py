from pathlib import Path
import sys,json,hashlib,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.gr00t_n17.policy import RemotePolicy
source=r/"native_speaker_h40_rates_20261022/episodes/task087_A_pose_h40_rate0.25_seed115/policy/inferences";out=r/"matched_native_contact_withdrawal_20261022";out.mkdir(exist_ok=False);rows=[]
base_instruction=json.loads((source/"inference_00004.json").read_text())["instruction"]
prompts=[("original",base_instruction),("release","Release the speaker button now. Pull your right hand backward toward your body and away from the speaker."),("arms_down","The speaker is adjusted. Lower both arms to your sides and leave the speaker alone."),("right_down","Move your right hand down and back toward your right hip. Keep clear of the speaker."),("chest","The speaker is adjusted. Bring your right hand back to your chest, away from the speaker."),("hips","The speaker is adjusted. Put your hands on your hips and stop touching the speaker."),("home","Return both arms to the home position. Stop interacting with the speaker."),("back","Move your right hand backwards. Retract your arm away from the speaker."),("elbow","Bend your right elbow to bring your hand back toward your body. Release the speaker button."),("stop","Stop pressing. Move both hands away from the speaker and hold them near your body."),("original_repeat",base_instruction),("release_repeat","Release the speaker button now. Pull your right hand backward toward your body and away from the speaker.")]
for index in [4,5]:
 src=source/f"sensors_{index:05d}.npz";oldrec=json.loads((source/f"inference_{index:05d}.json").read_text())
 with np.load(src) as z:base={k:z[k].copy() for k in z.files}
 with np.load(source/oldrec["actions_file"]) as z:original_action={k:z[k].copy() for k in z.files}
 actions={};details={}
 for label,prompt in prompts:
  p=RemotePolicy("http://127.0.0.1:5578",out/f"input{index}_{label}",oldrec["inference_seed"]);assert p.metadata["files_sha256"]==json.loads((source/"model_receipt.json").read_text())["files_sha256"]
  obs={g:{k.split(".",1)[1]:v.copy() for k,v in base.items() if k.startswith(g+".")} for g in ["video","state"]};obs["language"]={p.metadata["modalities"]["language"]["modality_keys"][0]:[[prompt]]};a,_=p.get_action(obs);actions[label]=a
  rec=json.loads((p.out/"inference_00000.json").read_text());assert rec["inference_wall_s"]>0
  for field in ["sensors","actions"]:assert hashlib.sha256((p.out/rec[field+"_file"]).read_bytes()).hexdigest()==rec[field+"_sha256"]
  with np.load(p.out/rec["sensors_file"]) as z:assert all(np.array_equal(z[k],v) for k,v in base.items())
  delta=a["right_wrist_eef_9d"][0,:,:3]-base["state.right_wrist_eef_9d"][0,0,:3]
  details[label]={"prompt":prompt,"right_EEF_mean_delta_xyz_m_first8":np.mean(delta[:8],axis=0).tolist(),"right_EEF_mean_delta_xyz_m_late24to40":np.mean(delta[24:],axis=0).tolist(),"right_EEF_all40_delta_xyz_m":delta.tolist()}
 duplicate={key:all(np.array_equal(actions[key][k],actions[key+"_repeat"][k]) for k in actions[key]) for key in ["original","release"]};assert all(duplicate.values());baseline_equal=all(np.array_equal(actions["original"][k],original_action[k]) for k in original_action);assert baseline_equal
 rows.append({"source":str(src),"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),"seed":oldrec["inference_seed"],"exact_duplicate_controls":duplicate,"original_prediction_matches_archived_physical_run":baseline_equal,"details":details})
result={"scope":"24 input-only language counterfactuals on actual native87 post-contact snapshots. Exact identical RGB/state/seed/checkpoint within each snapshot, duplicate controls and archived-baseline replay query. No physical motion or task/persona success credit; model output numerical direction alone is not native success.","audits_passed":True,"queries":24,"rows":rows};(out/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
