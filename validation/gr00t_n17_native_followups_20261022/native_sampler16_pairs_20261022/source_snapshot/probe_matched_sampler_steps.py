from pathlib import Path
import sys,json,hashlib
import numpy as np
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.gr00t_n17.policy import RemotePolicy,JOINT_GROUPS
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/'matched_sampler_steps_20261021';out.mkdir(exist_ok=False)
beverage=r/'native_persona_beverage_finger_20261021/episodes/task018_A_joint_finger_toolminus90_seed119';bp=json.loads((beverage.parents[1]/'protocol.json').read_text());ba=next(t['prompt'] for t in bp['trials'] if t['persona']=='A');bb=next(t['prompt'] for t in bp['trials'] if t['persona']=='B')
button=r/'native_persona_speaker_pose_slow_20261021/episodes/task087_A_pose_toolminus90_rate0.05_seed115';pa=next(t['prompt'] for t in json.loads((button.parents[1]/'protocol.json').read_text())['trials'] if t['persona']=='A');release="Release the button now. Pull both hands backward toward your own body and away from the speaker. Do not touch either button or push the speaker. Hold your hands away and leave the speaker standing still."
rows=[];ids=[];weights=None
for case,folder,indices,prompts in [('beverage',beverage,[0,30],[('A',ba),('B',bb),('A_repeat',ba)]),('button',button,[0,12],[('press',pa),('release',release),('press_repeat',pa)])]:
 for index in indices:
  src=folder/'policy/inferences'/f'sensors_{index:05d}.npz'
  with np.load(src) as z:base={k:z[k].copy() for k in z.files}
  outputs={};details={}
  for steps,url in [(4,'http://127.0.0.1:5578'),(16,'http://127.0.0.1:5580')]:
   outputs[steps]={};details[steps]={}
   for label,prompt in prompts:
    policy=RemotePolicy(url,out/f'{case}_{index}_steps{steps}_{label}',10000+index);meta=policy.metadata
    if weights is None:weights=meta['files_sha256']
    assert meta['files_sha256']==weights and meta['code_revision']=='dac54b313160c201c450f97df0fd74ebd379c892'
    if steps==16:assert meta['effective_denoising_steps']==16 and meta['loaded_default_denoising_steps']==4
    obs={'video':{},'state':{}}
    for key,value in base.items():g,k=key.split('.',1);obs[g][k]=value.copy()
    lk=meta['modalities']['language']['modality_keys'][0];obs['language']={lk:[[prompt]]};a,_=policy.get_action(obs);outputs[steps][label]=a
    receipt=json.loads((policy.out/'inference_00000.json').read_text());ids.append(receipt['request_id']);assert receipt['inference_seed']==10000+index and receipt['inference_wall_s']>0
    if steps==16:assert receipt['effective_denoising_steps']==16
    for field in ['sensors','actions']:assert hashlib.sha256((policy.out/receipt[field+'_file']).read_bytes()).hexdigest()==receipt[field+'_sha256']
    with np.load(policy.out/receipt['sensors_file']) as z:assert all(np.array_equal(z[k],v) for k,v in base.items())
    details[steps][label]={'prompt':prompt,'model_inference_wall_s':receipt['inference_wall_s'],'delta_xyz_first8_m':{side:np.mean(a[f'{side}_wrist_eef_9d'][0,:8,:3]-base[f'state.{side}_wrist_eef_9d'][0,0,:3],axis=0).tolist() for side in ['left','right']}}
  first,second,repeat=[x[0] for x in prompts];rows.append({'case':case,'source_input':str(src),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'seed':10000+index,'duplicate_prompt_actions_exact':{str(st):all(np.array_equal(outputs[st][first][k],outputs[st][repeat][k]) for k in outputs[st][first]) for st in [4,16]},'max_joint_action_change4to16':{label:max(float(np.max(np.abs(outputs[4][label][k]-outputs[16][label][k]))) for k in JOINT_GROUPS) for label in [first,second]},'details':details})
assert len(ids)==len(set(ids));result={'scope':'24input-only matched sampling-step counterfactuals, not physical/task/persona success. Same pinned weights/SDK and exact raw input/seed within snapshot.4steps GPU2 vs16steps GPU1; GPU nuisance disclosed, duplicate controls record local determinism. No inference of persona fidelity from numeric action differences alone.','audits_passed':True,'queries':len(ids),'rows':rows};(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
