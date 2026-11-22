"""Reconcile fixed criterion physical confusion controls before any policy trial."""
import json,hashlib,subprocess,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'outputs/claims/signing_semantics_v3_20261020'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--controls',default='go_controls01');p.add_argument('--contract',default='semantic_contract_v3.json');p.add_argument('--reviews',default='control_visual_reviews.json');p.add_argument('--out',default='semantic_control_gate.json');a=p.parse_args()
 contract=read(B/a.contract);assert sha(ROOT/'scripts/signing_go_v3.py')==contract['checker_sha256'];assert sha(ROOT/'scripts/components_signing_go_v3.py')==contract['driver_sha256']
 cases=['positive','wrong_thumb','open_fingers','wrong_palm','backward','slow','repeated','no_action'];rows=[]
 for name in cases:
  run=B/a.controls/f'{name}_attempt01';v=read(run/'verification.json');r=read(run/'semantic_result_v31/result.json');trace=read(run/'trace.json')
  assert v['status']=='EXECUTED' and v['implementation_sha256']==contract['driver_sha256'] and v['pose_updates_after_reset']==0
  assert r['checker_sha256']==contract['checker_sha256'] and r['trace_sha256']==sha(run/'trace.json') and r['verification_sha256']==sha(run/'verification.json')
  assert r['scoped_lexical_task_success']==('PASS' if name=='positive' else 'FAIL')
  assert all(np.isfinite(f['link_positions_m']).all() and np.isfinite(f['joint_positions_rad']).all() for f in trace)
  actual=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')],text=True));assert actual==len(trace)
  renders=[d for d in sorted(run.parent.glob(run.name+'_review_attempt*')) if (d/'render_verification.json').is_file()]
  assert renders, 'saved-state render missing'
  render=renders[-1];rv=read(render/'render_verification.json')
  assert rv['status']=='PASS_SAVED_STATE_RENDER' and rv['max_link_translation_readback_error_m']<1e-6 and not rv['physical_states_or_actions_changed']
  assert rv['trace_sha256']==sha(run/'trace.json') and rv['verification_sha256']==sha(run/'verification.json') and rv['video_sha256']==sha(render/'replay.mp4')
  rc=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(render/'replay.mp4')],text=True));assert rc==actual==rv['frames']
  rows.append(dict(name=name,result_sha256=sha(run/'semantic_result_v31/result.json'),trace_sha256=sha(run/'trace.json'),frames=actual,status=r['scoped_lexical_task_success']))
 pos=read(B/a.controls/'control_attempt01/verification.json');neg=read(B/a.controls/'no_action_attempt01/verification.json');assert pos['implementation_sha256']==neg['implementation_sha256']==contract['driver_sha256'];assert pos['actuation_control']['measured_delta_rad']>=.1 and pos['actuation_control']['max_joint_error_rad']<=.2 and neg['no_action_max_drift_rad']<=.03
 probe=B/'go_orientation_control01/orientation_repeat_compensation_probe_attempt01';r=read(probe/'semantic_result_v31/result.json');assert r['scoped_lexical_task_success']=='FAIL';assert all(not r['terms'][s+'_one_orientation_stroke'] for s in ['left','right'])
 review=read(B/a.reviews);assert all(n in review for n in cases)
 for name,item in review.items():
  assert item['viewed'] is True
  for path,h in item['images'].items():assert sha(ROOT/path)==h
 gate=dict(status='VALIDATED_SCOPED_CONTROLS',contract_sha256=sha(B/a.contract),checker_sha256=contract['checker_sha256'],driver_sha256=contract['driver_sha256'],cases=rows,orientation_probe_result_sha256=sha(probe/'semantic_result_v31/result.json'),review_sha256=sha(B/a.reviews),source_annotation_sha256=sha(B/'sources/annotation.json'),scope='Scripted observation/actuation/checker tests; independent primary documentation supplies lexical definition, not these synthetic controls.',posthoc_checker_corrections=['3.0.1 exact-three-frame hold comparison','3.1 orientation-phase counterexample repair'],new_model_trials=0)
 (B/a.out).write_text(json.dumps(gate,indent=2));print(json.dumps(gate))
if __name__=='__main__':main()
