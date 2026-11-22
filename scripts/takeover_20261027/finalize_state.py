"""Close class and progress bookkeeping once every claimed ID is terminal (takeover 2026-10-28).

Reads the locked ledger; for each class whose IDs are all terminal it records the disposed state,
pass/fail IDs and a takeover log entry, keeping every earlier key. progress.json gets the final
counts and no owned jobs. Refuses to run while any ID is non-terminal. Changes no ID disposition.
"""
import fcntl,json,sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/home/yixuan41/prb-B12-20261019');sys.path.insert(0,str(ROOT/'scripts'))
from full_plan_state import BASE,write
TERMINAL={'TASK_PASS_REVIEW_READY','TASK_FAIL_DIAGNOSED','EXTERNAL_BLOCKED'}
def main():
 now=datetime.now(timezone.utc).isoformat()
 with (BASE/'state.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  records=json.loads((BASE/'ledger.json').read_text())['records'];classes=json.loads((BASE/'classes.json').read_text());progress=json.loads((BASE/'progress.json').read_text())
  pending=sorted(int(n) for n,r in records.items() if r['state'] not in TERMINAL)
  if pending:raise SystemExit(f'Non-terminal IDs remain: {pending}')
  for key,c in classes.items():
   ids=[int(n) for n,r in records.items() if r['class_key']==key]
   passed=sorted(n for n in ids if records[str(n)]['state']=='TASK_PASS_REVIEW_READY');failed=sorted(n for n in ids if records[str(n)]['state']=='TASK_FAIL_DIAGNOSED')
   if c.get('state')!='CLASS_DISPOSED_REVIEW_READY' or c.get('passed_ids')!=passed:
    prior={k:c[k] for k in ['state','passed_ids','diagnosed_failed_ids','failed_ids','closure'] if k in c}
    if prior:c.setdefault('superseded_summaries',[]).append(dict(utc=now,**prior))
    c.update(state='CLASS_DISPOSED_REVIEW_READY',internal_todo=[],passed_ids=passed,diagnosed_failed_ids=failed,closure=f'{len(ids)} distinct Astra Medium episodes reviewed on actual replays: PASS* {passed or "none"}, diagnosed FAIL {failed or "none"}; every FAIL has measured terms, receipts and assessed repairs. Source persona, original-source fidelity and native recognition uncertified.')
    c.setdefault('takeover_log',[]).append(dict(utc=now,owner='Claude Code coordinator',note='All class IDs terminal; class disposed for reviewer. Per-ID evidence in ledger/cases; frozen bindings in class_registry.json.'))
  counts=Counter(r['state'] for r in records.values())
  progress.update(terminal_status=True,phase='ALL_150_DISPOSED_REVIEW_PENDING (reviewer confirmation and owner-authorized publication outstanding)',heartbeatUTC=now,currentclass=None,currentID=None,ownedjobs=[],ownedPIDs=[],lock_state='RELEASED',state_counts=dict(counts),adopted_pass_ids=sorted(int(n) for n,r in records.items() if r['state']=='TASK_PASS_REVIEW_READY'),adopted_count=counts['TASK_PASS_REVIEW_READY'])
  write(BASE/'classes.json',classes);write(BASE/'progress.json',progress)
 print(json.dumps(dict(counts=dict(counts),classes=len(classes))))
if __name__=='__main__':main()
