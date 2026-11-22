from pathlib import Path
import sys,json,hashlib
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.gr00t_n17.policy import RemotePolicy
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");source=r/'native_persona_speaker_release_20261021/episodes/task087_A_pose_rate0.05_release4.5_seed116';out=r/'matched_native_speaker_language_20261021';out.mkdir(exist_ok=False);protocol=json.loads((source.parents[1]/'protocol.json').read_text());a=next(t['prompt'] for t in protocol['trials'] if t['persona']=='A');b=next(t['prompt'] for t in protocol['trials'] if t['persona']=='B');release="Release the button now. Pull both hands backward toward your own body and away from the speaker. Do not touch either button or push the speaker. Hold your hands away and leave the speaker standing still."
prompts=[('A',a),('B',b),('release',release),('retract','Retract your right hand away from the button and back toward your chest. Stop touching the speaker.'),('backward','Move your right hand backward by ten centimeters toward yourself. Move away from the speaker without touching it.'),('release_repeat',release)];rows=[];all_ids=[]
for index in [0,14,26]:
 path=source/'policy/inferences'/f'sensors_{index:05d}.npz'
 with np.load(path) as z:base={k:z[k].copy() for k in z.files}
 outputs={};details={}
 for label,prompt in prompts:
  remote=RemotePolicy('http://127.0.0.1:5578',out/f'input{index}_{label}',9000+index);obs={'video':{},'state':{}}
  for key,value in base.items():g,k=key.split('.',1);obs[g][k]=value.copy()
  key=remote.metadata['modalities']['language']['modality_keys'][0];obs['language']={key:[[prompt]]};action,_=remote.get_action(obs);outputs[label]={k:v.copy() for k,v in action.items()}
  details[label]={'prompt':prompt,'delta_xyz_first8_m':{s:np.mean(action[f'{s}_wrist_eef_9d'][0,:8,:3]-base[f'state.{s}_wrist_eef_9d'][0,0,:3],axis=0).tolist() for s in ['left','right']},'delta_xyz_full40_m':{s:np.mean(action[f'{s}_wrist_eef_9d'][0,:,:3]-base[f'state.{s}_wrist_eef_9d'][0,0,:3],axis=0).tolist() for s in ['left','right']}}
  receipt=json.loads((remote.out/'inference_00000.json').read_text());all_ids.append(receipt['request_id']);assert receipt['model_revision']=='2fc962b973bccdd5d8ce4f67cc63b264d6886495' and receipt['code_revision']=='dac54b313160c201c450f97df0fd74ebd379c892' and receipt['inference_seed']==9000+index
  for field in ['sensors','actions']:assert hashlib.sha256((remote.out/receipt[field+'_file']).read_bytes()).hexdigest()==receipt[field+'_sha256']
  with np.load(remote.out/receipt['sensors_file']) as z:assert set(z.files)==set(base) and all(np.array_equal(z[k],v) for k,v in base.items())
 rows.append({'source_input':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'seed':9000+index,'duplicate_release_exact_all_actions':all(np.array_equal(outputs['release'][k],outputs['release_repeat'][k]) for k in outputs['release']),'details':details})
assert len(all_ids)==len(set(all_ids));result={'scope':'18input-only paired counterfactual queries, not physical episodes or native/persona success. Same complete RGB/state and seed within each snapshot; only text changes. Local pelvis+X forward. No conclusion of direction correctness from numeric differences alone.','audits_passed':True,'queries':len(all_ids),'rows':rows};(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
