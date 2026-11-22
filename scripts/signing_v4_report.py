"""Reconcile independent actual trials; never promote cohort or waived acceptance."""
import csv,json,hashlib,subprocess,sys
import numpy as np
from pathlib import Path
from datetime import datetime,timezone
from b12_signing_ids import B12_IDS
from b13_signing_ids import B13_IDS
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'outputs/claims/signing_semantics_v4_20261022'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ids=sorted(set(B12_IDS)|set(B13_IDS));assert len(ids)==100 and not set(B12_IDS)&set(B13_IDS)
 index={r['number']:r for r in read(ROOT/'motion_player/index.json')['samples']};trials=[]
 for folder in sorted(B.glob('*_attempt*')):
  if not folder.name.split('_')[0].isdigit() or not (folder/'execution.json').exists():continue
  protocol=read(folder/'protocol.json');execution=read(folder/'execution.json');audit=read(folder/'inference_audit.json');result=read(folder/'semantic_result/result.json');clip=protocol['clip'];assert clip in ids
  for p,h in protocol['source_files'].items():assert sha(folder/'job'/p)==h
  assert execution['driver_exit']==0 and execution['broker_exit']==0 and execution['frozen_source_hashes_intact'];assert audit['status']=='PASS_INFERENCE_AND_ACTION_PROVENANCE' and audit['model_calls']<=2 and audit['executed_actions']<=12
  run=folder/'job/evidence';events=read(run/'autonomous_events.json');assert all(e['result']['status']=='success' for e in events);trace=read(run/'trace.json');v=read(run/'verification.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and trace[-1]['t']<=20.00001
  assert result['trace_sha256']==sha(run/'trace.json') and result['verification_sha256']==sha(run/'verification.json')
  assert all(np.isfinite(f['link_positions_m']).all() and np.isfinite(f['link_quaternions_wxyz']).all() and np.isfinite(f['joint_positions_rad']).all() for f in trace)
  frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]))
  assert frames==len(trace)
  if 'commanded_joint_velocities_rad_s' in trace[0]:
   caps=np.array([1.8 if any(x in name for x in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for name in v['joint_names']]);assert all(np.all(np.abs(f['commanded_joint_velocities_rad_s'])<=caps+1e-12) for f in trace)
  review=run.parent/'evidence_review_attempt01/visual_review.json';viewed=review.exists() and read(review).get('viewed',False)
  if viewed:
   for p,h in read(review)['images'].items():assert sha(ROOT/p)==h
  status=result.get('scoped_lexical_task_success',result.get('authored_task_success'));status='PASS*' if status in ['PASS','PASS*'] else status
  measured_status=status;valid_interface=not (folder/'interface_defect.json').exists()
  if not valid_interface:status='NOT_VALIDATED'
  if status=='PASS*':assert viewed,'passing trial pending actual review'
  trials.append(dict(id=clip,trial=folder.name,authored_task=status,measured_manual_result=measured_status,valid_public_interface=valid_interface,model_calls=audit['model_calls'],actions=audit['executed_actions'],frames=len(trace),simulated_seconds=v['simulated_seconds'],maximum_action_end_tracking_error_rad=max(e['result']['max_joint_target_error_rad'] for e in events),visual_review=viewed,path=str(folder.relative_to(ROOT)),failed_terms=[k for k,v in result['terms'].items() if not v],metrics=result['metrics']))
 rows=[]
 for i in ids:
  ts=[t for t in trials if t['id']==i];latest=ts[-1] if ts else None;row=index[i]
  rows.append(dict(id=i,cohort='B12' if i in B12_IDS else 'B13',dataset=row['dataset'],source_id=row['sample_id'],label=row['action'],authored_task=latest['authored_task'] if latest else 'NOT_EVALUATED',prospective_v4_trials=len(ts),benchmark_task='NOT_VALIDATED',source_persona='N/A',general_language_recognition='NOT_VALIDATED',team_done=False,evidence=latest['path'] if latest else '',criterion='GO-MANUAL-FORWARD-3.1' if i in [303,304] else 'TID-ACIKMAK-AUTHORED-MANUAL-4.0' if i in [225,226,246] else 'NOT_VALIDATED'))
 with (B/'checkercoverage.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary=dict(updatedUTC=datetime.now(timezone.utc).isoformat(),scope='Authored fixed-pelvis G1/Sharpa, gravity/self-collision disabled; scoped manual tasks only',cohort_records=100,authored_pass_ids=[r['id'] for r in rows if r['authored_task']=='PASS*'],authored_failed_ids=[r['id'] for r in rows if r['authored_task']=='FAIL'],unevaluated_ids=[r['id'] for r in rows if r['authored_task']=='NOT_EVALUATED'],benchmark_not_validated=100,source_persona='N/A',v4_trials=trials,preserved_v3_failed_trials=2,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','--binary'])).hexdigest(),seed='UNSEEDED',external_publication=False,formal_team_done=False)
 (B/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k not in ['v4_trials','unevaluated_ids']}))
if __name__=='__main__':main()
