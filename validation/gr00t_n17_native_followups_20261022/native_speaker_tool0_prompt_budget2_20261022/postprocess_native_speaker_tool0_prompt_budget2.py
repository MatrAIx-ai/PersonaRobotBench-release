from pathlib import Path
import sys,json,hashlib,time
import numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");o=r/'native_speaker_tool0_prompt_budget2_20261022';sys.path[:0]=[str(repo),str(repo/'tasks')]
from beverage_selection.trajectory import evaluate_trace
from painter_speaker_volume.task_logic import evaluate as evaluate_speaker
p=json.loads((o/'protocol.json').read_text());h=Path('/proc/1726686')
while h.exists():
 try:c=(h/'cmdline').read_bytes()
 except FileNotFoundError:break
 if b'run_native_speaker_tool0_prompt_budget2.py' not in c:break
 time.sleep(5)
criteria=json.loads((repo/'tasks/painter_speaker_volume/config/success_criteria.json').read_text());rows=[];ids=[]
for t in p['trials']:
 d=o/'episodes'/t['id'];assert json.loads((d/'process_exit.json').read_text())['returncode']==0
 repcheck=json.loads((d/'report.json').read_text());assert repcheck['renderer_reset_probe']['requested'] is False;assert repcheck['renderer_reset_probe']['at_first_capture']['/rtx/rendermode']=='RealTimePathTracing';assert repcheck['renderer_reset_probe']['at_last_capture']['/rtx/rendermode']=='RealTimePathTracing'
 adapter=json.loads((d/'policy/adapter.json').read_text());assert adapter['pose_joint_blend_weight']==t['pose_weight'] and adapter['inference_budget_chunks']==t['inference_budget']
 rep=json.loads((d/'report.json').read_text());steps=round(t['seconds']*120);assert rep['status']=='completed' and rep['physics_steps']==steps and abs(rep['measured_physics_elapsed_s']-t['seconds'])<1e-6
 for name,digest in rep['evidence_sha256'].items():assert hashlib.sha256((d/name).read_bytes()).hexdigest()==digest
 trace=[json.loads(x) for x in (d/'native_trace.jsonl').read_text().splitlines()];assert len(trace)==steps+1 and all(abs(x['time_s']-i/120)<1e-7 for i,x in enumerate(trace))
 score=json.loads((d/'native_score.json').read_text());cross={a:(evaluate_trace(trace,a) if t['task']==18 else evaluate_speaker(trace,a,criteria)) for a in 'AB'};assert cross[t['persona']]['success']==score['success'] and cross['B' if t['persona']=='A' else 'A']['success']==score['wrong_persona_success'];assert cross[t['persona']].get('valid_trace',cross[t['persona']]['checks'].get('valid_trace'))
 meta=json.loads((d/'policy/inferences/model_receipt.json').read_text());assert meta['effective_denoising_steps']==16 and meta['loaded_default_denoising_steps']==4
 old=Path(t['baseline_episode']);oldmeta=json.loads((old/'policy/inferences/model_receipt.json').read_text());assert meta['files_sha256']==oldmeta['files_sha256']
 receipts=[json.loads(f.read_text()) for f in sorted((d/'policy/inferences').glob('inference_*.json'))];assert len(receipts)==rep['model_inferences']>0
 for i,x in enumerate(receipts):
  assert x['inference_seed']==t['seed']+i and x['model_revision']==p['model_revision'] and x['code_revision']=='dac54b313160c201c450f97df0fd74ebd379c892' and x['instruction']==t['prompt'] and x['effective_denoising_steps']==16 and x['inference_wall_s']>0
  for field in ['sensors','actions']:assert hashlib.sha256((d/'policy/inferences'/x[field+'_file']).read_bytes()).hexdigest()==x[field+'_sha256']
  ids.append(x['request_id'])
 with np.load(d/'policy/inferences/sensors_00000.npz') as a,np.load(old/'policy/inferences/sensors_00000.npz') as b:
  initial={'state_exact':all(np.array_equal(a[k],b[k]) for k in a.files if k.startswith('state.')),'rgb_mean_absolute_difference_255':float(np.mean(np.abs(a['video.ego_view'].astype(float)-b['video.ego_view'].astype(float))))}
 if t['inference_budget']:
  stop=json.loads((d/'policy/inference_budget.json').read_text());assert len(receipts)==t['inference_budget']==stop['model_inferences'];assert abs(stop['complete_chunks_exhausted_at_s']-(2/3+t['inference_budget']*t['execute_steps']/30))<1e-6
  after=[x for x in trace if x['time_s']>=stop['complete_chunks_exhausted_at_s']+1/120-1e-7];assert len(after)>1000 and all(x['joint_targets_rad']==stop['held_last_applied_targets_rad'] for x in after)
 else:assert not (d/'policy/inference_budget.json').exists()
 baseline=json.loads((old/'native_score.json').read_text());rows.append({'trial':t['id'],'task':t['task'],'persona':t['persona'],'success':score['success'],'wrong_persona_success':score['wrong_persona_success'],'native_checks':score['checks'],'cross_persona_scores':cross,'inferences':len(receipts),'baseline_success':baseline['success'],'baseline_episode':str(old),'initial_input_vs_baseline':initial})
assert len(ids)==len(set(ids))
for n,digest in p['source_sha256'].items():assert hashlib.sha256((repo/n).read_bytes()).hexdigest()==digest
for n,digest in p['derived_source_sha256'].items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==digest
for n,digest in json.loads((o/'native_dependency_manifest.json').read_text())['files_sha256'].items():assert hashlib.sha256((repo/n).read_bytes()).hexdigest()==digest
result={'scope':'Original87 paired complete-chunk execution budget with16-step ODE sampler, same fixed checkpoint weights. Every original native check required. Matched initial-state/pixel nuisances and inference-GPU difference disclosed; not a general success-rate estimate.','audits_passed':True,'completed':len(rows),'native_successes':sum(x['success'] for x in rows),'live_requests':len(ids),'rows':rows};(o/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
