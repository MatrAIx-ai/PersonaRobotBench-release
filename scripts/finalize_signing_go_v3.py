"""Reconcile measured GO pilot artifacts; no batch-wide semantic promotion."""
import csv,json,hashlib,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'outputs/claims/signing_semantics_v3_20261020'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reconcile(run):
 p=read(run/'protocol.json');ex=read(run/'execution.json');a=read(run/'inference_audit.json');v=read(run/'job/evidence/verification.json');s=read(run/'semantic_result/result.json');trace=read(run/'job/evidence/trace.json');rvpath=run/'job/evidence_review_attempt01/render_verification.json';rv=read(rvpath);review=read(run/'visual_review.json')
 assert p['clip']==v['clip']==303 and p['model']=='gpt-6-astra' and p['effort']=='medium'
 assert ex['driver_exit']==0 and ex['broker_exit']==0 and ex['frozen_source_hashes_intact']
 assert a['status']=='PASS_INFERENCE_AND_ACTION_PROVENANCE' and a['model_calls']<=2 and a['executed_actions']<=12
 assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['source_motion_used'] is False
 assert max(f['t'] for f in trace)<=20 and all(np.isfinite(f['joint_positions_rad']).all() and np.isfinite(f['link_positions_m']).all() and np.isfinite(f['link_quaternions_wxyz']).all() for f in trace)
 for k in ['trace','verification']:
  h=sha(run/f'job/evidence/{k}.json');assert h==s[k+'_sha256']==rv[k+'_sha256']
 assert s['checker_sha256']==p['source_files']['scripts/signing_go_v3.py'] and p['semantic_contract_sha256']==sha(run/'job/semantic_contract.json')
 for relative,h in p['source_files'].items():assert sha(run/'job'/relative)==h
 video=rvpath.parent/'replay.mp4';count=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(video)],text=True))
 assert count==rv['frames']==len(trace) and rv['max_link_translation_readback_error_m']<1e-6 and rv['video_sha256']==sha(video) and not rv['physical_states_or_actions_changed']
 assert review['viewed']
 for image,h in review['images'].items():assert sha(ROOT/image)==h
 return dict(run=str(run.relative_to(ROOT)),scoped_lexical_task_success=s['scoped_lexical_task_success'],failed_terms=[k for k,v in s['terms'].items() if not v],model_calls=a['model_calls'],actions=a['executed_actions'],frames=count,seed=v['seed'],commit=p['commit'],diff_sha256=p['diff_sha256'],contract_sha256=p['semantic_contract_sha256'],checker_sha256=s['checker_sha256'],runtime=p['runtime'],inference_audit=str((run/'inference_audit.json').relative_to(ROOT)),semantic_result=str((run/'semantic_result/result.json').relative_to(ROOT)),replay=str(video.relative_to(ROOT)),review=str((run/'visual_review.json').relative_to(ROOT)))
def main():
 runs=sorted(B.glob('303_astra_v31_attempt*'));assert len(runs)==2
 trials=[reconcile(r) for r in runs]
 old=list(csv.DictReader((ROOT/'outputs/claims/signing_semantics_v2_20261019/checkercoverage.csv').open()));assert len(old)==100 and len({r['id'] for r in old})==100
 rows=[]
 for r in old:
  go=r['id']=='303';rows.append(dict(id=r['id'],batch=r['batch'],language=r['language'],gloss=r['gloss'],historical_measured=r['measured'],prospective_trials=2 if go else 0,scoped_lexical_task_success=trials[-1]['scoped_lexical_task_success'] if go else 'NOT_EVALUATED',benchmark_automatic_task_success='NOT_VALIDATED',source_persona_success='N/A',criterion='GO-MANUAL-FORWARD-3.1' if go else ('TID-ABDOMEN-COMPONENT-3.0 necessary only' if r['gloss']=='hungry' else ''),evidence=trials[-1]['semantic_result'] if go else r['diagnosis_path']))
 with (B/'checkercoverage.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary=dict(status='TESTED_SCOPED_PILOT_MILESTONE',full_batch_complete=False,benchmark_semantic_pass=0,benchmark_not_validated=100,scoped_GO_latest_result=trials[-1]['scoped_lexical_task_success'],prospective_trials=trials,unexecuted_under_v3=99,tests={'GO_and_existing_regression':58,'new_TID_components':4},counterexample_repair='3.0.1 false PASS preserved; 3.1 rejects compensated repeated orientation; physical repeat-with-arm-motion control also fails',TID='Necessary concurrent abdomen proxy/palm-up/flatness/lateral reversal, explicit hand side. Old physical lateral control fails. No lexical sufficiency or model trial.',preserved_failures=['coordinator_adversarial/repeated_orientation_compensated_forward_result.json','prefixed_v301/','go_controls01/backward_attempt01_review_attempt01/','303_astra_v31_attempt01/'],limits=['Scoped manual variant only; no ASL fluency, grammar, all GO variants or benchmark-wide validity','Engineering timing/anatomy margins, not population recognition rates','Fixed base, gravity/self-collision disabled, authored mounts','Source persona N/A; no waiver; no team formal DONE'],commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
 (B/'summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps({'trials':[t['scoped_lexical_task_success'] for t in trials],'coverage':len(rows)}))
if __name__=='__main__':main()
