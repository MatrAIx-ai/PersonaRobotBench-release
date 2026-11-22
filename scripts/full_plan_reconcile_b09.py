"""Read-only reconciliation of already validated B09 evidence; no new rollout."""
import json,hashlib,subprocess
from pathlib import Path
from full_plan_state import BASE,record,write
OLD=Path('/home/yixuan41/prb-B09-20261019');B=OLD/'outputs/claims/B09_full_20261019';FIX=OLD/'outputs/claims/617_repair_20261019'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 summary=read(B/'summary.json');repair=read(FIX/'summary.json');resources=read(B/'terminal_resource_recheck.json');missing={r['id']:r for r in resources['gait_source_files']};adopted=[]
 for row in summary['records']:
  n=row['id'];folder=BASE/'cases'/str(n);folder.mkdir(parents=True,exist_ok=True)
  selected=[FIX/(x['condition']+'_attempt01') for x in repair['conditions']] if n==617 else [B/value for value in row['current_condition_attempts'].values()]
  allart={};conditions=[]
  for i,run in enumerate(selected):
   a=read(run/'final_evidence_audit.json');protocol=read(run/'protocol.json');assert a['clip']==n and a['status'] in ['PASS_EVIDENCE_INTEGRITY','PASS'];assert protocol['model']=='gpt-6-astra' and protocol['reasoning_effort']=='medium'
   for name,h in protocol['source_files'].items():assert sha(run/'job'/name)==h,(n,name)
   walk=n<=48;phys=run/('job/evidence' if walk else 'physics');v=read(phys/'verification.json');assert v.get('clip',v.get('number'))==n
   if walk:
    task=phys/'walking_results.json';assert read(task)['outcome']=='PASS' and all(read(task)['checks'].values());assert a['raw_output_action_discrepancies']==0 and a['trace_sha256']==sha(phys/'trace.json');review=run/'visual_review.json';rr=read(review);assert rr['status']=='INSPECTED' and sha(run/rr['artifact'])==rr['sha256'];assert sha(run/'replay/replay.mp4')==a['media']['video_sha256']
   else:
    task=phys/'original_checker_report.json';original=read(task);assert original['pytest_exit_code']==0 and original['session_complete'];assert all(c['status']=='PASS' for c in original['results']['execution']['conditions']);quality=read(phys/'autonomy_persona_results.json');assert quality['physical_quality']['outcome']=='PASS' and quality['persona']['outcome']=='PASS';assert quality['recovery']['outcome'] in ['PASS','NOT_APPLICABLE'];review=run/'replay/visual_review.json'
    if not review.exists():review=run/'visual_review.json'
    reviewed=read(review);assert reviewed.get('status') in ['INSPECTED','PASS_VISUAL_REVIEW','REVIEWED'] or reviewed.get('viewed') or reviewed.get('reviewed')
    image=(run/reviewed['artifact']) if 'artifact' in reviewed else (review.parent/reviewed['image']);assert sha(image)==reviewed['sha256']
   paths=dict(task_result=task,inference_audit=run/'final_evidence_audit.json',physical_verification=phys/'verification.json',visual_review=review,protocol=run/'protocol.json',replay=run/'replay/replay.mp4')
   allart.update({f'condition{i}_{k}':p for k,p in paths.items()});conditions.append(dict(name=run.name,paths={k:str(p) for k,p in paths.items()},sha256={k:sha(p) for k,p in paths.items()},task='PASS',physical='PASS',designed_persona='N/A' if walk else 'PASS',source_persona='N/A',visual_review='Existing actual review reused with image binding; not a new visual claim'))
   if i==0:allart.update(paths)
  source=dict(id=n,index_row=row['source_identity'],original_source_fidelity='NOT_VALIDATED',source_persona='N/A',source_persona_basis='No independently supported source-persona checker; old NOT_VALIDATED preserved historically',source_recovery_logs={str(B/f):sha(B/f) for f in ['resource_history_search.json','terminal_resource_recheck.json','source_manifest_audit.json']})
  if n in missing:
   p=OLD/missing[n]['path'];source['approved_expected_source_path']=str(p);source['exists_now']=p.exists();source['external_dependency']='Authorized original Gait3D selected SMPL frames/archive index and capture timing unavailable at approved expected path; data custodian must supply authorized source archive. Authored walking task is separate.'
   assert not p.exists(),'new source data available; audit before declaring gap'
  else:source['external_dependency']='Original NTU source reconstruction/persona support not validated by authored contact fixture; see preserved source recovery logs.'
  write(folder/'source_mapping.json',source);write(folder/'case_review.json',dict(id=n,state='TASK_PASS_REVIEW_READY',task_success='PASS*',scope=row['scope'] if n!=617 else repair['scope'],conditions=conditions,source_persona='N/A',source_fidelity='NOT_VALIDATED',designed_persona='N/A' if n<=48 else 'PASS',old_summary_sha256=sha(B/'summary.json'),historical_failure_preserved=n==617,supersession='Three fresh repaired617 conditions replace stale physicalFAIL for current authored handoff; no rerun or old-output mutation.' if n==617 else 'Existing distinct actual episode evidence reused; no rerun.',formal_done=False))
  allart.update(case_review=folder/'case_review.json',source_mapping=folder/'source_mapping.json');record(n,state='TASK_PASS_REVIEW_READY',task_success='PASS*',source_persona='N/A',designed_persona='N/A' if n<=48 else 'PASS',source_fidelity='NOT_VALIDATED',internal_todo=[],artifacts={k:str(v) for k,v in allart.items()},sha256={k:sha(v) for k,v in allart.items()});adopted.append(n)
 write(BASE/'b09_adoption.json',dict(ids=adopted,source_preserved=True,no_new_rollouts=True,scope='Authored task/physical evidence only; external original-source gaps separated',repaired_617=True))
if __name__=='__main__':main()
