"""Sequential B09 matched persona conditions and historical stress reproduction."""
import fcntl
import argparse
import json
import os
import subprocess
import sys
import time
from b09_run_owned import ROOT,BASE,utc,atomic
from b09_queue import outage,event
from components_runtime import resolve_runtime

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repaired',action='store_true');args=parser.parse_args()
    lock=(BASE/'contact_queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runtime=resolve_runtime(ROOT)
    state=dict(status='RUNNING',pid=os.getpid(),completed=[])
    conditions=([(617,'A','none'),(617,'B','none'),(618,'A','none'),(618,'B','none')] if args.repaired else
        [(617,'B','none'),(618,'A','none'),(618,'B','none'),(617,'B','short_motion_once')])
    state_path=BASE/('contact_repair_queue.json' if args.repaired else 'contact_queue.json')
    for clip,persona,stress in conditions:
        name=f'{clip}_{persona}_'+('stress_' if stress!='none' else '')+('attempt02' if args.repaired else 'attempt01');folder=BASE/name
        if folder.exists():raise FileExistsError(folder)
        command=[sys.executable,str(ROOT/'scripts/b09_contact_run.py'),'--clip',str(clip),'--persona',persona,'--stress',stress,'--out',str(folder)]
        if args.repaired:command+=['--repair-control',str(BASE/'contact_repaired_positive01')]
        event('CONTACT_ATTEMPT_START',id=clip,persona=persona,stress=stress,command=command)
        state.update(current=name,heartbeat_utc=utc());atomic(state_path,state)
        with (BASE/(name+'.launch.log')).open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                state.update(heartbeat_utc=utc(),runner_pid=child.pid);atomic(state_path,state);time.sleep(5)
        failure=outage(folder)
        if failure:
            state.update(status='AUTH_OR_RATE_LIMIT_BLOCKED',reason=failure);atomic(state_path,state);return
        if child.returncode!=0:
            event('CONTACT_EXECUTION_FAILURE',id=clip,folder=str(folder));continue
        with (folder/'finalize.log').open('w') as log:
            child=subprocess.Popen(runtime.command([ROOT/'scripts/b09_contact_finalize.py','--run',folder]),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                state.update(heartbeat_utc=utc(),finalizer_pid=child.pid);atomic(state_path,state);time.sleep(5)
        state['completed'].append(dict(condition=name,finalizer_exit=child.returncode))
        event('CONTACT_CONDITION_ENDED',id=clip,condition=name,finalizer_exit=child.returncode)
    state.update(status='FINISHED_PENDING_REVIEW',current=None,heartbeat_utc=utc());atomic(state_path,state)

if __name__=='__main__':main()
