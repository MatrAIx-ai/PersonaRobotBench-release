"""Durable B09 serial queue; every result remains independently fail-closed."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from b09_run_owned import ROOT,BASE,atomic,utc
from components_runtime import resolve_runtime

def event(kind,**kw):
    with (BASE/'events.jsonl').open('a') as f:
        f.write(json.dumps(dict(utc=utc(),event=kind,**kw))+'\n');f.flush();os.fsync(f.fileno())

def outage(folder):
    for p in [folder/'broker.log',*folder.glob('job/inference/*/stderr.log')]:
        if p.exists() and re.search(r'usage limit|rate.limit|quota exceeded|not logged in|authentication.*fail|refresh.token.*fail|401 Unauthorized',p.read_text(errors='replace'),re.I):
            return str(p)
    return None

def main():
    p=argparse.ArgumentParser();p.add_argument('--ids',nargs='+',type=int,required=True);a=p.parse_args()
    assert len(a.ids)==len(set(a.ids)) and all(i in range(2,49) for i in a.ids)
    lock=(BASE/'walking_queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runtime=resolve_runtime(ROOT)
    state=dict(status='RUNNING',pid=os.getpid(),ids=a.ids,current_id=None,completed=[],failures=[])
    for clip in a.ids:
        folder=BASE/f'{clip}_walk_attempt01'
        if folder.exists():raise FileExistsError(f'Inspect existing attempt before resumption: {folder}')
        state.update(current_id=clip,heartbeat_utc=utc());atomic(BASE/'queue.json',state)
        command=[sys.executable,str(ROOT/'scripts/b09_walking_run.py'),'--clip',str(clip),'--out',str(folder)]
        event('WALKING_ATTEMPT_START',id=clip,command=command)
        with (BASE/f'{clip}_walk_attempt01.launch.log').open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state['runner_pid']=child.pid
            while child.poll() is None:
                state['heartbeat_utc']=utc();atomic(BASE/'queue.json',state);time.sleep(5)
        failure=outage(folder)
        if failure:
            state.update(status='AUTH_OR_RATE_LIMIT_BLOCKED',reason=failure,heartbeat_utc=utc())
            atomic(BASE/'queue.json',state);event('REQUESTS_STOPPED',reason=failure);return
        audit_command=runtime.command([ROOT/'scripts/b09_verify.py','--run',folder])
        with (folder/'independent_verification.log').open('w') as log:
            audit=subprocess.run(audit_command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        progress=json.loads((BASE/'progress.json').read_text());row=next(r for r in progress['ids'] if r['id']==clip)
        evidence=folder/'final_evidence_audit.json'
        if audit.returncode==0 and evidence.exists():
            result=json.loads(evidence.read_text());row.update(semantic_task=result['semantic_task'],diagnostic_status='PASS_EVIDENCE_INTEGRITY',
                physical_quality='PASS' if all(result['checks'][k] for k in ['finite_measured_states','dense_monotonic_measurements','unit_quaternions','free_base_physics','upright_stable','supported_body','stance_not_sliding','no_base_jumps','bounded_joint_velocity']) else 'FAIL',
                designed_persona='N/A',source_persona='NOT_VALIDATED',state='blocked',
                unresolved_dependencies=['Original Gait3D source frames/authorization catalog unavailable on Rocky; source replay/fidelity cannot be verified'],
                evidence=str(folder),visual_review='PENDING',metrics=result['metrics'])
            row['coverage']['fresh_astra_receipts']=result['model_calls'];state['completed'].append(clip)
            event('WALKING_MEASURED_RESULT',id=clip,semantic=result['semantic_task'],receipts=result['model_calls'],source_fidelity='NOT_VALIDATED')
        else:
            row.update(state='failed',diagnostic_status='ARTIFACT_VERIFICATION_FAILED',evidence=str(folder))
            state['failures'].append(clip);event('WALKING_ATTEMPT_FAILURE',id=clip,driver_returncode=child.returncode,audit_returncode=audit.returncode)
        progress.update(current_id=None,heartbeat_utc=utc(),owned_pids=[])
        progress['counts']={k:sum(r['state']==k for r in progress['ids']) for k in ['queued','running','complete','failed','blocked']}
        atomic(BASE/'progress.json',progress)
        state['heartbeat_utc']=utc();atomic(BASE/'queue.json',state)
        # A repeated implementation failure stops the queue for diagnosis, never blind retries.
        if len(state['failures'])>=3:
            state.update(status='NEEDS_CAUSAL_DIAGNOSIS',current_id=None);atomic(BASE/'queue.json',state);return
    state.update(status='FINISHED_WITH_SOURCE_RESOURCE_GAPS',current_id=None,heartbeat_utc=utc())
    atomic(BASE/'queue.json',state)

if __name__=='__main__':main()
