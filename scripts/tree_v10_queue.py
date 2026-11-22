"""Durable sequential first attempts for a validated class, never auto visual PASS."""
import fcntl,json,os,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
from full_plan_state import ROOT,BASE,write,record
from signing_tree_v10 import evaluate
from audit_signing_inference import audit
B=BASE/'tree_v10';IDS=[212,231,232,251,252,271,272,291,292]
def state(**fields):write(B/'queue_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**fields))
def launch_args(n,out):
 return [sys.executable,str(ROOT/'scripts/tree_v10_run.py'),'--clip',str(n),'--out',str(out),'--driver',str(ROOT/'scripts/components_signing_generic_v9.py'),'--checker',str(ROOT/'scripts/signing_tree_v10.py'),'--positive-control',str(B/'control_evidence/control_attempt01/verification.json'),'--no-action-control',str(B/'control_evidence/no_action_attempt01/verification.json'),'--contract',str(B/'contract.json'),'--semantic-controls',str(B/'control_gate.json'),'--thumb-validation',str(ROOT/'outputs/claims/signing_semantics_v4_20261022/thumb_validation.json'),'--arm-validation',str(BASE/'arm_v6/validation.json')]
def main():
 with (B/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while json.loads((BASE/'ledger.json').read_text())['records']['211']['state']!='TASK_PASS_REVIEW_READY':state(status='WAITING_INDEPENDENT_211_REPLAY_REVIEW',remaining=IDS);time.sleep(15)
  completed=[]
  for n in IDS:
   row=json.loads((BASE/'ledger.json').read_text())['records'][str(n)]
   if row['state']=='TASK_PASS_REVIEW_READY':completed.append(n);continue
   out=B/f'{n}_attempt01'
   if out.exists():raise RuntimeError(f'Existing {out}; inspect its owned process/evidence rather than duplicate inference')
   cmd=launch_args(n,out);write(B/f'queue_claim_{n}.json',dict(id=n,queue_pid=os.getpid(),command=cmd,utc=datetime.now(timezone.utc).isoformat()));state(status='RUNNING_FIRST_ATTEMPT',current_id=n,completed=completed)
   record(n,state='MODEL_REPAIR',internal_todo=['Fresh distinct tree10 episode then audit, actual saved-state replay and visual review'])
   with (B/f'{n}_attempt01_launcher.log').open('x') as log:code=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
   if code:raise RuntimeError(f'{n} runner exited {code}; diagnose provenance/physics before more inference')
   result=evaluate(out/'job/evidence',out/'semantic_result');proof=audit(out.resolve());write(out/'inference_audit.json',proof)
   raw=result['authored_task_success'];record(n,state='REPLAY_REVIEW_PENDING' if raw=='PASS*' else 'FAIL_REPAIR_PENDING',task_success=raw,internal_todo=['Actual visual review/readback and adoption' if raw=='PASS*' else 'Diagnose failed measured terms, assess/fix causal defect without lowering frozen criteria'],provisional_result=str(out/'semantic_result/result.json'))
   render=[sys.executable,str(ROOT/'scripts/full_plan_render.py'),'--runs',f'tree_v10/{n}_attempt01/job/evidence','--tag',f'tree{n}','--renderer',str(ROOT/'scripts/components_signing_go_render.py'),'--view','upper']
   with (B/f'{n}_render.log').open('x') as log:code=subprocess.run(render,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
   if code:raise RuntimeError(f'{n} replay export failed; recover saved trace, do not rerun inference')
   completed.append(n);state(status='CASE_NUMERIC_AND_REPLAY_COMPLETE_PENDING_REAL_VISUAL_REVIEW',current_id=n,completed=completed,raw_task_success=raw)
  state(status='QUEUE_FINISHED_PENDING_VISUAL_REVIEW_OR_REPAIR',completed=completed,never_auto_visual_pass=True)
  with (BASE/'state.lock').open('a') as guard:
   fcntl.flock(guard,fcntl.LOCK_EX);p=BASE/'classes.json';d=json.loads(p.read_text());d['autsl:tree'].update(state='MODEL_EPISODES_DONE_REVIEW_PENDING',implementation_owner='local coordinator /root continues actual review and repairs; master skip duplicates',internal_todo=['Review actual per-ID replays and adopt valid PASS evidence; diagnose any measured failures']);write(p,d)
if __name__=='__main__':
 try:main()
 except Exception as e:
  state(status='QUEUE_NEEDS_DIAGNOSIS_NO_AUTOMATIC_RETRY',error=repr(e),traceback=traceback.format_exc());raise
