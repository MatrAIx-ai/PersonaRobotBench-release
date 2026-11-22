from pathlib import Path
import sys,json,hashlib,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.gr00t_n17.policy import RemotePolicy
cohort=r/"native_speaker_h40_sampler16_rates_20261022";source=cohort/"episodes/task087_A_pose_h40_rate0.1_seed115_steps16/policy/inferences";out=r/"matched_native_speaker_prompt16_spaced_20261022";out.mkdir(exist_ok=False);protocol=json.loads((cohort/"protocol.json").read_text());a=next(t["prompt"] for t in protocol["trials"] if t["persona"]=="A");b=next(t["prompt"] for t in protocol["trials"] if t["persona"]=="B")
prompts=[("original_A",a),("original_B",b),("brief_A","Turn the speaker down to 30 percent. Quickly tap the blue minus button once, then release it and move your hand away."),("brief_B","Turn the speaker up to 70 percent. Quickly tap the orange plus button once, then release it and move your hand away."),("symmetric_A","I prefer quiet music at 30 percent volume. Press the blue minus button once, then release it and withdraw your hand. Keep the speaker still."),("symmetric_B","I prefer loud music at 70 percent volume. Press the orange plus button once, then release it and withdraw your hand. Keep the speaker still."),("original_A_repeat",a),("original_B_repeat",b)];rows=[]
for index in [0,3]:
 src=source/f"sensors_{index:05d}.npz";old=json.loads((source/f"inference_{index:05d}.json").read_text())
 with np.load(src) as z:base={k:z[k].copy() for k in z.files}
 with np.load(source/old["actions_file"]) as z:baseline={k:z[k].copy() for k in z.files}
 outputs={};details={}
 for label,prompt in prompts:
  p=RemotePolicy("http://127.0.0.1:5580",out/f"input{index}_{label}",old["inference_seed"]);assert p.metadata["effective_denoising_steps"]==16 and p.metadata["files_sha256"]==json.loads((source/"model_receipt.json").read_text())["files_sha256"]
  obs={g:{k.split(".",1)[1]:v.copy() for k,v in base.items() if k.startswith(g+".")} for g in ["video","state"]};obs["language"]={p.metadata["modalities"]["language"]["modality_keys"][0]:[[prompt]]};action,_=p.get_action(obs);outputs[label]=action
  rec=json.loads((p.out/"inference_00000.json").read_text());assert rec["inference_wall_s"]>0 and rec["effective_denoising_steps"]==16
  for field in ["sensors","actions"]:assert hashlib.sha256((p.out/rec[field+"_file"]).read_bytes()).hexdigest()==rec[field+"_sha256"]
  with np.load(p.out/rec["sensors_file"]) as z:assert all(np.array_equal(z[k],v) for k,v in base.items())
  details[label]={"prompt":prompt,"delta_first8_xyz_m":{s:np.mean(action[s+"_wrist_eef_9d"][0,:8,:3]-base["state."+s+"_wrist_eef_9d"][0,0,:3],axis=0).tolist() for s in ["left","right"]},"delta_full40_xyz_m":{s:np.mean(action[s+"_wrist_eef_9d"][0,:,:3]-base["state."+s+"_wrist_eef_9d"][0,0,:3],axis=0).tolist() for s in ["left","right"]}}
 duplicate={key:all(np.array_equal(outputs[key][k],outputs[key+"_repeat"][k]) for k in outputs[key]) for key in ["original_A","original_B"]};assert all(duplicate.values());baseline_equal=all(np.array_equal(outputs["original_A"][k],baseline[k]) for k in baseline);assert baseline_equal
 rows.append({"source":str(src),"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),"seed":old["inference_seed"],"exact_duplicate_controls":duplicate,"original_prediction_matches_archived_physical_run":baseline_equal,"details":details})
result={"scope":"16 input-only matched persona-language counterfactuals at16-step sampler; fixed original native87 image/state/seed/model. No motion/task/persona success credit. Numeric output differences alone do not establish appropriate persona behavior.","audits_passed":True,"queries":16,"rows":rows};(out/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
