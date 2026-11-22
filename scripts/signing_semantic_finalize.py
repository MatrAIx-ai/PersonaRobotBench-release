"""Publish local strict semantic reports with explicit per-class blockers; no default PASS."""
import collections,csv,datetime,json,os,subprocess
from pathlib import Path
from check_signing_semantics import ROOT,CONTRACT,read,sha
BASE=ROOT/'outputs/claims/B12_B13_semantic_20261019'
def atomic(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');os.replace(t,p)
def calibration(name):
 p=BASE/name;progress=read(p/'progress.json')
 if not progress.get('terminal'):raise RuntimeError('Calibration still active: '+name)
 rows=[json.loads(l) for l in (p/'scoring.jsonl').read_text().splitlines()]
 assert len(rows)==progress['completed']
 for row in rows:
  work=p/row['request_id']/'judge';receipt=read(work/'invocation.json');response=read(work/'response.json')
  assert receipt['model']=='gpt-6-astra' and receipt['reasoning_effort']=='medium'
  assert receipt['response_sha256']==sha(work/'response.json') and receipt['events_sha256']==sha(work/'events.jsonl') and receipt['prompt_sha256']==sha(work/'prompt.txt')
  assert all(sha(path)==digest for path,digest in receipt['images'].items())
  assert response['label']==row['predicted'] and row['formal_pass'] is False
  wire=[json.loads(l) for l in (work/'events.jsonl').read_text().splitlines()]
  assert any(e.get('type')=='turn.completed' for e in wire)
  assert not any(e.get('type')=='item.completed' and e.get('item',{}).get('type') in ('command_execution','mcp_tool_call','web_search') for e in wire), 'Blind judge used tools'
 confusion=collections.Counter((r['expected'],r['predicted']) for r in rows if r['mode']=='normal')
 normal=[r for r in rows if r['mode']=='normal'];controls=[r for r in rows if r['mode'] not in ('normal','robot_exploratory')]
 return dict(name=name,normal_count=len(normal),normal_correct=sum(r['expected']==r['predicted'] for r in normal),normal_abstained=sum(r['predicted']=='UNKNOWN' for r in normal),controls=controls,robot_exploratory=[r for r in rows if r['mode']=='robot_exploratory'],confusion=[dict(expected=a,predicted=b,count=n) for (a,b),n in confusion.items()],receipts_verified=True,validated_semantic_checker=False,limitations=['Small primary-source calibration set','No calibrated robot-domain positives','No complete wrong-location/handshape/occlusion control set','Same-model judgment not independent ground truth'],rows=rows)
def media(folder):
 p=folder/'inspection_replay'
 if not (p/'render_verification.json').exists():
  choices=sorted(folder.glob('inspection_replay_attempt*/render_verification.json'));assert choices;p=choices[-1].parent
 r=read(p/'render_verification.json');e=folder/'job/evidence'
 assert r['status']=='PASS_SAVED_STATE_RENDER' and r['trace_sha256']==sha(e/'trace.json') and r['verification_sha256']==sha(e/'verification.json') and r['video_sha256']==sha(p/'replay.mp4')
 assert r['max_link_translation_readback_error_m']<1e-6
 probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','json',str(p/'replay.mp4')]))
 assert int(probe['streams'][0]['nb_read_frames'])==r['frames']
 from PIL import Image,ImageStat
 for snap in r['snapshots']:assert max(ImageStat.Stat(Image.open(p/snap['path']).convert('RGB')).stddev)>1
 return dict(status='VERIFIED_LEGACY_DIAGNOSTIC_MEDIA',path=str(p),frames=r['frames'],render_readback_error_m=r['max_link_translation_readback_error_m'],receipt_sha256=sha(p/'render_verification.json'))
def main():
 tid=calibration('auxiliary_judge_v1');asl=calibration('auxiliary_asl_judge_v1');atomic(BASE/'calibration_results.json',dict(TID=tid,ASL=asl,formal_semantic_passes=0))
 controls=read(BASE/'physical_controls_v1/gate.json');assert controls['physics_gate']=='PASS' and controls['acceptance']=='NOT_ACCEPTED'
 assert controls['implementation_sha256']==sha(ROOT/'scripts/components_signing_diagnostic.py')
 state=read(BASE/'progress.json');registry=read(CONTRACT);coverage={};records=[]
 for identity,rec in state['records'].items():
  result=read(rec['semantic_report']);assert result['semantic_status'] in ('NOT_VALIDATED','BLOCKED') and result['acceptance']=='NOT_ACCEPTED'
  key=rec['language']+':'+rec['gloss'];contract=registry['contracts'][key];cal=tid if rec['language']=='TID' else asl
  support=[x for x in cal['rows'] if x['mode']=='normal' and x['expected']==rec['gloss']]
  gap=contract['remaining_criteria']
  blocker='No independently calibrated robot-domain semantic checker. '+gap
  if rec['language']=='TID':blocker+=f". Blinded independent human positives recognized {sum(r['expected']==r['predicted'] for r in support)}/{len(support)}; abstained {sum(r['predicted']=='UNKNOWN' for r in support)}/{len(support)}"
  elif not support:blocker+='. No timed independent calibration positive for this class in the bounded primary animation set'
  else:blocker+='. Primary animation recognition is not robot-domain validation; cross-format query duplicate exclusion remains incomplete'
  coverage[key]=dict(contract=contract,independent_positive_count=len(support),positive_correct=sum(x['expected']==x['predicted'] for x in support),semantic_checker_validated=False,blocker=blocker)
  row=dict(rec,semantic_outcome=result['semantic_status'],automatic_task_success=result['semantic_status'],owner_acceptance='NOT_ACCEPTED',blocker=blocker,checker_version=registry['version'],checker_sha256=sha(ROOT/'scripts/check_signing_semantics.py'),contract_sha256=sha(CONTRACT),prospective=False,source_persona_success='N/A',strict_semantic_pass=False,measurements=result.get('metrics'),runtime=result.get('runtime'),seed=result.get('seed'),protocol_commit=result.get('commit'),protocol_diff_sha256=result.get('diff_sha256'),model_calls=result.get('model_calls',0),executed_actions=result.get('executed_actions',0))
  if rec.get('legacy_diagnostic_path'):row['legacy_media']=media(Path(rec['legacy_diagnostic_path']))
  else:row['legacy_media']=dict(status='NOT_RUN')
  records.append(row);rec.update(blocker=blocker,team_workflow='IN_PROGRESS',strict_semantic_pass=False)
 unresolved=[r['id'] for r in records]
 state.update(batch_status='BLOCKED_SEMANTIC_VALIDATION',terminal_status=True,team_workflow='IN_PROGRESS',currentID=None,currentclass=None,active_owned_pids=[],heartbeatUTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),unresolved_ids=unresolved,reason='No class has an independently validated complete robot semantic checker; no fresh evaluation launched under unvalidated thresholds',external_publication='NOT_AUTHORIZED')
 atomic(BASE/'progress.json',state);atomic(BASE/'checker_coverage.json',coverage)
 report=dict(title='STRICT B12+B13 SEMANTIC REVIEW — NOT COMPLETE',status=state['batch_status'],total=100,strict_semantic_passes=0,unresolved_ids=unresolved,counts=state['strict_counts'],records=records,acceptance_policy=state['new_acceptance_policy'],physical_controls=controls,calibration_report=str(BASE/'calibration_results.json'),local_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),no_fresh_semantic_rollouts=True,external_publication='NOT_AUTHORIZED')
 atomic(BASE/'summary.json',report)
 for batch in ['B12','B13']:
  rows=[r for r in records if r['batch']==batch];atomic(BASE/(batch+'_formal_review.json'),dict(batch=batch,status='BLOCKED_SEMANTIC_VALIDATION',strict_pass=0,total=50,team_workflow='IN_PROGRESS',records=rows))
  fields=['id','language','gloss','semantic_outcome','owner_acceptance','source_persona_success','legacy_diagnostic_path','semantic_report','blocker']
  with (BASE/(batch+'_formal_review.csv')).open('w') as f:
   writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
  (BASE/(batch+'_formal_review.md')).write_text(f'# {batch}: strict semantic review BLOCKED\n\n0/50 strict semantic PASS. Historical diagnostics are not semantic success. Source persona N/A. Team workflow IN_PROGRESS; external publication not authorized.\n\n| ID | Language / gloss | Semantic status | Blocker |\n|---|---|---|---|\n'+''.join(f"| {r['id']} | {r['language']} / {r['gloss']} | {r['semantic_outcome']} | {r['blocker']} |\n" for r in rows))
 (BASE/'summary.md').write_text('# B12+B13 strict semantic review: BLOCKED, not COMPLETE\n\n0/100 strict semantic PASS. B12 has 5 preserved diagnostic episodes and 45 unexecuted IDs; B13 has 50 preserved diagnostic episodes. All 100 remain unresolved for strict semantics. No waiver or diagnostic result grants new acceptance.\n\nTwenty language-specific definitions and independent sources were inventoried. All 55 historical physical episodes were audited and their saved-state media hash/frame bindings checked. Two close-view pilots were actually reviewed. The executable v0.1 screen reports measurement and calibration gaps; it is not a certified recognizer.\n\nTID blinded positive recognition: '+str(tid['normal_correct'])+'/'+str(tid['normal_count'])+'; UNKNOWN: '+str(tid['normal_abstained'])+'. ASL primary-animation recognition: '+str(asl['normal_correct'])+'/'+str(asl['normal_count'])+'. See calibration_results.json for confusion variants, no-op controls and exploratory robot judgments. These are not prospective task passes.\n\nRequired next dependency: independently calibrated robot anatomical landmarks and handshape/orientation/temporal measurements, validated with language-specific positives and confusion negatives. Source persona remains N/A. Shared runtime unchanged; no external publication.\n\nPer-ID details: B12_formal_review.json/csv/md and B13_formal_review.json/csv/md. Preserved acquisition failures: support_download.log and support_download_attempt02.log; successful bounded recovery: sources/autsl_independent_attempt03. Historical inference failures remain at their original attempt paths.\n')
 atomic(BASE/'all100_evidence_manifest.json',dict(algorithm='sha256',files={str(p.relative_to(BASE)):sha(p) for p in BASE.rglob('*') if p.is_file() and not p.is_symlink() and p.name not in ('all100_evidence_manifest.json','finalization.log')}))
 print(json.dumps(dict(status=state['batch_status'],strict_pass=0,unresolved=100,counts=state['strict_counts'])))
if __name__=='__main__':main()
