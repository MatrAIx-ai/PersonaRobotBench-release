"""Sequential distinct first attempts for one validated signing class (takeover 2026-10-27).

Generalises tree_v10_queue.py / hurry remaining_first_attempts.py: frozen contract, semantic
control gate and class physical gate are re-validated before every episode; each ID gets its own
new directory and real Astra Medium episode. After each episode: inference audit, frozen checker,
dense hand/body guard, saved-state near render and unreviewed review sheets. Never marks a visual
review or adopts a PASS; usage-limit failures pause the queue as infrastructure.
"""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/home/yixuan41/prb-B12-20261019');sys.path.insert(0,str(ROOT/'scripts'))
from full_plan_state import BASE,write,record,update
from signing_guard_evidence_v1 import validate_class
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def usage_limited(run):
 for events in (run/'job/inference').glob('*/events.jsonl'):
  if 'usage limit' in events.read_text().lower():return str(events)
def main():
 p=argparse.ArgumentParser()
 for name in ['--class-dir','--runner','--driver','--checker','--contract','--gate','--physical-gate','--positive-control','--no-action-control','--thumb-validation','--arm-validation']:p.add_argument(name,type=Path,required=name!='--arm-validation')
 p.add_argument('--class-key',required=True);p.add_argument('--ids',type=int,nargs='+',required=True);p.add_argument('--attempt',type=int,default=1);p.add_argument('--view',default='upper');p.add_argument('--stem-suffix',default='');a=p.parse_args()
 D=a.class_dir.resolve();status_path=D/'takeover_queue_status.json'
 def status(**kw):write(status_path,dict(utc=datetime.now(timezone.utc).isoformat(),queue_pid=os.getpid(),class_key=a.class_key,**kw))
 def run_child(args,log,n):
  with Path(log).open('x') as f:
   child=subprocess.Popen([sys.executable,*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
   while child.poll() is None:status(state='OWNED_CHILD_RUNNING_OR_SHARED_LOCK_WAIT',current_id=n,child_pid=child.pid,command=list(map(str,args)));time.sleep(15)
   return child.returncode
 def must(args,log,n):
  code=run_child(args,log,n)
  if code:raise RuntimeError(f'{Path(str(args[0])).name} exit {code} for {n}; preserve and diagnose')
 with (D/'takeover_queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);done=[]
  for n in a.ids:
   row=json.loads((BASE/'ledger.json').read_text())['records'][str(n)]
   if row['state'] in ['TASK_PASS_REVIEW_READY','TASK_FAIL_DIAGNOSED','EXTERNAL_BLOCKED']:done.append(n);continue
   validate_class(a.physical_gate,a.gate)
   assert json.loads((BASE/'driver_health.json').read_text())['gpu_launch_permission'] is True
   out=D/f'{n}{a.stem_suffix}_attempt{a.attempt:02d}'
   if out.exists():raise RuntimeError(f'Existing {out}; no duplicate episode or overwrite permitted')
   record(n,state='MODEL_REPAIR',internal_todo=['Distinct policy attempt, audit, score, collider check and actual visual review'],pending_attempt=str(out))
   update(phase='model evaluation',currentclass=a.class_key,currentID=n)
   write(D/f'{n}{a.stem_suffix}_attempt{a.attempt:02d}_prelaunch_binding.json',dict(id=n,time=datetime.now(timezone.utc).isoformat(),bindings={str(x):sha(x) for x in [a.contract,a.gate,a.physical_gate,a.checker,a.driver]},no_policy_recipe=True))
   args=[a.runner,'--clip',n,'--out',out,'--driver',a.driver,'--checker',a.checker,'--positive-control',a.positive_control,'--no-action-control',a.no_action_control,'--contract',a.contract,'--semantic-controls',a.gate,'--thumb-validation',a.thumb_validation]
   if a.arm_validation:args+=['--arm-validation',a.arm_validation]
   code=run_child(args,D/f'{n}{a.stem_suffix}_attempt{a.attempt:02d}_launcher.log',n)
   raw=out/'job/evidence';rel=out.relative_to(BASE)
   if code:
    hit=usage_limited(out) if out.exists() else None
    if hit:
     write(out/'infrastructure_failure.json',dict(id=n,classification='INFRASTRUCTURE_ZERO_INFERENCE',cause='Codex account usage limit',evidence=hit,model_semantic_failure=False))
     record(n,state='MODEL_REPAIR',internal_todo=['Usage-limit infrastructure failure; fresh attempt after quota returns'])
     status(state='PAUSED_USAGE_LIMIT',current_id=n,evidence=hit,done=done);return
    report=raw/'verification.json'
    if not (report.exists() and json.loads(report.read_text()).get('status')=='FAIL' and json.loads(report.read_text()).get('astra_decisions')):raise RuntimeError(f'runner exit {code} for {n}; preserve and diagnose, no inference retry')
    # Real model episode whose requested action was rejected/failed: audit receipts, replay saved trace, continue.
    must(['scripts/audit_signing_failed_execution.py','--run',out,'--out',out/'failed_inference_audit.json'],out/'failed_audit.log',n)
    record(n,state='FAIL_REPAIR_PENDING',task_success='FAIL_RUNTIME_ACTION',internal_todo=['Actual rejected action diagnosis and replay review'],pending_attempt=str(out))
    must(['scripts/full_plan_render.py','--runs',f'{rel}/job/evidence','--tag',f'{D.name}_{n}{a.stem_suffix}_attempt{a.attempt:02d}','--renderer',ROOT/'scripts/components_signing_go_render.py','--view',a.view],out/'render.log',n)
    frames=len(json.loads((raw/'trace.json').read_text()));picks=sorted({0,frames//6,frames//3,frames//2,(2*frames)//3,(5*frames)//6,frames-1})
    must(['scripts/signing_raw_contact_sheet.py','--run',raw,'--out',out/'raw_review','--frames',*picks,'--crop',260,90,700,560],out/'raw_sheet.log',n)
    done.append(n);status(state='CASE_RUNTIME_ACTION_FAILURE_PENDING_REVIEW',current_id=n,done=done);continue
   v=json.loads((raw/'verification.json').read_text())
   must(['scripts/audit_signing_inference.py','--run',out,'--out',out/'inference_audit.json'],out/'audit.log',n)
   must(['scripts/full_plan_evaluate_frozen.py','--run',out,'--checker-name',a.checker.name],out/'score.log',n)
   must(['scripts/signing_hand_body_guard_v1.py','--run',raw,'--out',out/'actual_collider_guard'],out/'guard.log',n)
   result=json.loads((out/'semantic_result/result.json').read_text());guard=json.loads((out/'actual_collider_guard/result.json').read_text())
   record(n,state='REPLAY_REVIEW_PENDING' if result['authored_task_success']=='PASS*' and guard['passed'] else 'FAIL_REPAIR_PENDING',task_success='PENDING_REVIEW',provisional_result=str(out/'semantic_result/result.json'),internal_todo=['Actual replay inspection and evidence adoption or measured failure diagnosis; no automatic pass'])
   must(['scripts/full_plan_render.py','--runs',f'{rel}/job/evidence','--tag',f'{D.name}_{n}{a.stem_suffix}_attempt{a.attempt:02d}','--renderer',ROOT/'scripts/components_signing_go_render.py','--view',a.view],out/'render.log',n)
   frames=len(json.loads((raw/'trace.json').read_text()));picks=sorted({0,frames//6,frames//3,frames//2,(2*frames)//3,(5*frames)//6,frames-1})
   must(['scripts/signing_raw_contact_sheet.py','--run',raw,'--out',out/'raw_review','--frames',*picks,'--crop',260,90,700,560],out/'raw_sheet.log',n)
   done.append(n);status(state='CASE_NUMERIC_AND_REPLAY_COMPLETE_PENDING_REAL_VISUAL_REVIEW',current_id=n,done=done,raw_task_success=result['authored_task_success'],guard_passed=guard['passed'])
  status(state='QUEUE_FINISHED_PENDING_VISUAL_REVIEW_OR_REPAIR',done=done,never_auto_visual_pass=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  Path(sys.argv[sys.argv.index('--class-dir')+1]).joinpath('takeover_queue_error.json').write_text(json.dumps(dict(error=repr(e),traceback=traceback.format_exc(),utc=datetime.now(timezone.utc).isoformat()),indent=2));raise
