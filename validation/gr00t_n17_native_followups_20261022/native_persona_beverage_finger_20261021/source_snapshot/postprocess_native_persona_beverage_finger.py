from pathlib import Path
import sys,json,hashlib,time
import numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");o=r/'native_persona_beverage_finger_20261021';sys.path[:0]=[str(repo),str(repo/'tasks')]
from beverage_selection.trajectory import evaluate_trace
p=json.loads((o/'protocol.json').read_text());h=Path('/proc/1543351')
while h.exists():
 try:c=(h/'cmdline').read_bytes()
 except FileNotFoundError:break
 if b'run_native_persona_beverage_finger.py' not in c:break
 time.sleep(5)
rows=[];ids=[];firsts={}
for t in p['trials']:
 d=o/'episodes'/t['id'];assert json.loads((d/'process_exit.json').read_text())['returncode']==0
 rep=json.loads((d/'report.json').read_text());assert all(v['position_error_m']<.005 and v['rotation_matrix_max_error']<.01 for v in rep['palm_reference_validation'].values());assert rep['status']=='completed' and rep['physics_steps']==3600 and abs(rep['measured_physics_elapsed_s']-30)<1e-6
 for name,digest in rep['evidence_sha256'].items():assert hashlib.sha256((d/name).read_bytes()).hexdigest()==digest
 trace=[json.loads(x) for x in (d/'native_trace.jsonl').read_text().splitlines()];assert len(trace)==3601
 native=json.loads((d/'native_score.json').read_text());cross={a:evaluate_trace(trace,a) for a in 'AB'};assert cross[t['persona']]['success']==native['success'] and cross['B' if t['persona']=='A' else 'A']['success']==native['wrong_persona_success'];assert cross[t['persona']]['valid_trace']
 receipts=[json.loads(f.read_text()) for f in sorted((d/'policy/inferences').glob('inference_*.json'))];assert len(receipts)==rep['model_inferences']>0
 for i,x in enumerate(receipts):
  assert x['inference_seed']==119+i and x['model_revision']==p['model_revision'] and x['code_revision']=='dac54b313160c201c450f97df0fd74ebd379c892' and x['instruction']==t['prompt'] and x['inference_wall_s']>0
  for field in ['sensors','actions']:assert hashlib.sha256((d/'policy/inferences'/x[field+'_file']).read_bytes()).hexdigest()==x[field+'_sha256']
  ids.append(x['request_id'])
 with np.load(d/'policy/inferences/sensors_00000.npz') as z:firsts[t['id']]={k:z[k].copy() for k in z.files}
 rows.append({'trial':t['id'],'persona':t['persona'],'mode':t['action_mode'],'success':native['success'],'wrong_persona_success':native['wrong_persona_success'],'checks':native['checks'],'cross_persona_scores':cross,'inferences':len(receipts),'max_object_displacement_m':{name:max(sum((x['objects'][name]['position'][j]-trace[0]['objects'][name]['position'][j])**2 for j in range(3))**.5 for x in trace) for name in trace[0]['objects']}})
assert len(ids)==len(set(ids))
assert hashlib.sha256((r/'native_finger_reference.py').read_bytes()).hexdigest()==p['reference_definition_sha256']
assert hashlib.sha256((r/'native_finger_policy.py').read_bytes()).hexdigest()==p['custom_policy_sha256']
assert hashlib.sha256((r/'run_native_finger_reference_episode.py').read_bytes()).hexdigest()==p['runner_sha256']
for name,digest in p['source_sha256'].items():assert hashlib.sha256((repo/name).read_bytes()).hexdigest()==digest
pairs=[]
for mode in ['joint','eef_ik_pose']:
 ts=[t for t in p['trials'] if t['action_mode']==mode];a,b=[firsts[t['id']] for t in ts];pairs.append({'mode':mode,'state_exact':all(np.array_equal(a[k],b[k]) for k in a if k.startswith('state.')),'rgb_mean_abs_difference_255':float(np.mean(np.abs(a['video.ego_view'].astype(float)-b['video.ego_view'].astype(float))))})
result={'scope':'Original task18 physical grasp/lift/transport/release and preference evaluators unchanged. No synthetic-success credit. Paired RGB nuisance measured; numeric differences alone do not establish persona fidelity.','audits_passed':True,'completed':len(rows),'native_successes':sum(x['success'] for x in rows),'live_requests':len(ids),'initial_input_pairs':pairs,'rows':rows};(o/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
